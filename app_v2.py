# ONIX track inspection dashboard.
# Run on the Pi:  python app_v2.py   then open http://<pi-ip>:5000
import csv, io, os, random, threading, time
from datetime import datetime

import cv2
import requests
from flask import Flask, Response, jsonify, send_file, send_from_directory
from fpdf import FPDF
from ultralytics import YOLO

# ------------------------- settings you can edit -------------------------
MODEL_PATH = "crack_model_ncnn_model"
CAMERA = 0          # 0 = USB webcam. For a phone IP camera: "http://PHONE-IP:8080/video"
CONF = 0.5          # minimum confidence (50%)
STATION = "Demo Track - Station A"
# Used only when the internet location lookup fails. Change to where you demo.
FALLBACK_LAT, FALLBACK_LON = 17.4948, 78.3996
FALLBACK_PLACE = "Kukatpally, Hyderabad (manual)"
LOG_FILE = "inspection_log.csv"
# --------------------------------------------------------------------------

model = YOLO(MODEL_PATH, task="detect")
os.makedirs("snaps", exist_ok=True)
app = Flask(__name__)

START = time.time()
latest = None          # newest JPEG frame
log = []               # detections of this session
last_seen = {}         # defect -> last time seen
streak = {}            # defect -> frames in a row
camera_ok = False
fps = 0.0
infer_ms = 0.0
location = {"lat": FALLBACK_LAT, "lon": FALLBACK_LON, "place": FALLBACK_PLACE,
            "source": "Manual fallback"}
battery = {"pct": 86.0}   # SIMULATED value (no real battery sensor yet)


# ------------------------------ location ------------------------------
def location_loop():
    """Find the approximate location from the network's public IP address."""
    while True:
        try:
            r = requests.get(
                "http://ip-api.com/json/?fields=status,lat,lon,city,regionName",
                timeout=5).json()
            if r.get("status") == "success":
                location.update(lat=r["lat"], lon=r["lon"],
                                place=f'{r["city"]}, {r["regionName"]}',
                                source="Wi-Fi / IP lookup")
        except Exception:
            pass                      # keep the last known location
        time.sleep(60)


# ----------------------- simulated battery + real stats -----------------------
def battery_loop():
    while True:
        time.sleep(30)
        battery["pct"] = max(15.0, battery["pct"] - random.choice([0, 0.5, 1]))


def cpu_temp():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return round(int(f.read()) / 1000, 1)
    except Exception:
        return None


def ram_percent():
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":")
                info[k] = int(v.split()[0])
        return round(100 * (1 - info["MemAvailable"] / info["MemTotal"]), 1)
    except Exception:
        return None


def counts():
    c = {}
    for d in log:
        c[d["defect"]] = c.get(d["defect"], 0) + 1
    return c


# ------------------------------ camera + AI ------------------------------
def save_csv(e):
    new = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "station", "defect", "confidence_pct", "lat", "lon",
                        "location_source", "snapshot"])
        w.writerow([e["time"], STATION, e["defect"], e["confidence"], e["lat"],
                    e["lon"], e["source"], e["snap"]])


def camera_loop():
    global latest, camera_ok, fps, infer_ms
    cam = cv2.VideoCapture(CAMERA)
    if isinstance(CAMERA, int):
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    prev = time.time()
    while True:
        ok, frame = cam.read()
        if not ok:
            camera_ok = False
            time.sleep(1)
            cam.release()
            cam = cv2.VideoCapture(CAMERA)
            continue
        camera_ok = True
        t0 = time.time()
        r = model(frame, imgsz=640, conf=CONF, verbose=False)[0]
        infer_ms = (time.time() - t0) * 1000
        view = r.plot()

        names = {}                         # defect -> best confidence
        for box in r.boxes:
            n = r.names[int(box.cls)]
            names[n] = max(names.get(n, 0), round(float(box.conf) * 100, 1))
        for name in list(streak):
            if name not in names:
                del streak[name]
        for name in names:
            streak[name] = streak.get(name, 0) + 1
            if streak[name] < 3:           # ignore one-frame flickers
                continue
            now = time.time()
            if now - last_seen.get(name, 0) > 5:   # log again after 5 s out of view
                stamp = datetime.now()
                snap_img = view.copy()
                h, w = snap_img.shape[:2]
                cv2.rectangle(snap_img, (0, h - 26), (w, h), (0, 0, 0), -1)
                text = (f"{stamp:%d-%m-%Y %H:%M:%S}  |  "
                        f"{location['lat']:.5f}, {location['lon']:.5f}")
                cv2.putText(snap_img, text, (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (255, 255, 255), 1, cv2.LINE_AA)
                fname = f"{int(now * 1000)}.jpg"
                cv2.imwrite(os.path.join("snaps", fname), snap_img)
                entry = {"no": len(log) + 1, "defect": name,
                         "confidence": names[name],
                         "time": stamp.strftime("%d-%m-%Y %H:%M:%S"),
                         "lat": round(location["lat"], 5),
                         "lon": round(location["lon"], 5),
                         "place": location["place"], "source": location["source"],
                         "snap": fname}
                log.append(entry)
                save_csv(entry)
            last_seen[name] = now

        t = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(t - prev, 1e-3))
        prev = t
        latest = cv2.imencode(".jpg", view)[1].tobytes()


def stream():
    while True:
        if latest:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + latest + b"\r\n"
        time.sleep(0.08)


# ------------------------------- web page -------------------------------
PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ONIX Track Inspector</title>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css">
<style>
:root{--bg:#070d1a;--card:#111b30;--card2:#16233f;--line:#22345a;--txt:#e8eefc;--mut:#8ea0c4;
--amber:#f5a623;--red:#ff4d4f;--green:#2ecc71;--cyan:#38bdf8}
*{box-sizing:border-box}
body{margin:0;background:radial-gradient(1200px 600px at 20% -10%,#14234a 0,var(--bg) 60%);
color:var(--txt);font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{display:flex;align-items:center;gap:16px;flex-wrap:wrap;padding:14px 22px;
border-bottom:1px solid var(--line);background:rgba(7,13,26,.7);backdrop-filter:blur(6px);position:sticky;top:0;z-index:5}
.logo{width:42px;height:42px;border-radius:12px;background:linear-gradient(135deg,var(--amber),#ff7a18);
display:grid;place-items:center;font-weight:900;color:#1a1200;letter-spacing:-1px}
h1{font-size:18px;margin:0}.sub{font-size:12px;color:var(--mut)}
.sp{flex:1}
.pill{display:flex;align-items:center;gap:6px;padding:6px 12px;border-radius:999px;background:var(--card);
border:1px solid var(--line);font-size:12px;color:var(--mut)}
.dot{width:8px;height:8px;border-radius:50%;background:var(--mut)}
.dot.on{background:var(--green);box-shadow:0 0 8px var(--green)}.dot.off{background:var(--red);box-shadow:0 0 8px var(--red)}
.clock{font-variant-numeric:tabular-nums;text-align:right}.clock b{font-size:18px;display:block}
main{padding:18px 22px;display:grid;gap:16px;grid-template-columns:minmax(0,2fr) minmax(300px,1fr)}
.col{display:grid;gap:16px;align-content:start;min-width:0}
.card{background:linear-gradient(180deg,var(--card2),var(--card));border:1px solid var(--line);
border-radius:16px;padding:14px;box-shadow:0 10px 30px rgba(0,0,0,.25)}
.card h3{margin:0 0 10px;font-size:12px;letter-spacing:.12em;text-transform:uppercase;color:var(--mut);
display:flex;justify-content:space-between;align-items:center}
.video{position:relative;border-radius:12px;overflow:hidden;background:#000;aspect-ratio:4/3;max-height:62vh}
.video img{width:100%;height:100%;object-fit:contain;display:block}
.live{position:absolute;top:10px;left:10px;background:rgba(0,0,0,.6);padding:5px 10px;border-radius:8px;
font-size:12px;font-weight:700;display:flex;gap:6px;align-items:center}
.live i{width:9px;height:9px;border-radius:50%;background:var(--red);animation:pulse 1.2s infinite}
.fpsbadge{position:absolute;top:10px;right:10px;background:rgba(0,0,0,.6);padding:5px 10px;border-radius:8px;font-size:12px}
.alert{position:absolute;left:0;right:0;bottom:0;padding:12px 16px;background:linear-gradient(90deg,#b4151a,#ff4d4f);
font-weight:800;display:none;animation:flash .6s infinite alternate}
@keyframes pulse{50%{opacity:.25}}@keyframes flash{to{filter:brightness(1.35)}}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.stat{padding:14px}.stat .v{font-size:26px;font-weight:800;margin-top:4px}.stat .s{font-size:12px;color:var(--mut)}
.ring{width:74px;height:74px;position:relative}.ring svg{transform:rotate(-90deg)}
.ring b{position:absolute;inset:0;display:grid;place-items:center;font-size:16px}
.batt{display:flex;gap:12px;align-items:center}
.tag{font-size:10px;padding:2px 7px;border-radius:6px;background:#2a3a63;color:#aebde0;margin-left:6px}
.list{max-height:56vh;overflow:auto;display:grid;gap:10px;padding-right:4px}
.item{display:flex;gap:10px;padding:10px;border-radius:12px;background:#0d1730;border:1px solid var(--line);align-items:center}
.item img{width:84px;height:63px;object-fit:cover;border-radius:8px;cursor:pointer;flex:none}
.item .n{font-weight:700;text-transform:capitalize}.item .m{font-size:12px;color:var(--mut)}
.chip{font-size:12px;font-weight:700;padding:2px 8px;border-radius:999px;background:rgba(245,166,35,.15);color:var(--amber)}
.new{animation:glow 2s}@keyframes glow{0%{box-shadow:0 0 0 2px var(--red)}100%{box-shadow:none}}
a{color:var(--cyan);text-decoration:none}
.btn{display:inline-flex;gap:8px;align-items:center;background:linear-gradient(135deg,var(--amber),#ff8a1f);color:#1a1200;
font-weight:800;border:0;padding:10px 16px;border-radius:10px;cursor:pointer;text-decoration:none;font-size:14px}
.btn.alt{background:var(--card);color:var(--txt);border:1px solid var(--line)}
.row{display:flex;gap:10px;flex-wrap:wrap}
.bottom{grid-column:1/-1;display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(280px,1fr))}
#map{height:230px;border-radius:12px;background:#0d1730}
.bar{margin:8px 0}.bar .t{display:flex;justify-content:space-between;font-size:13px;text-transform:capitalize}
.bar .b{height:8px;border-radius:6px;background:#0d1730;margin-top:4px;overflow:hidden}
.bar .b i{display:block;height:100%;background:linear-gradient(90deg,var(--amber),#ff7a18);transition:width .4s}
.kv{display:flex;justify-content:space-between;padding:7px 0;border-bottom:1px dashed var(--line);font-size:14px}
.kv span:first-child{color:var(--mut)}
.empty{color:var(--mut);text-align:center;padding:24px;font-size:14px}
.note{font-size:11px;color:var(--mut);margin-top:8px}
@media(max-width:900px){main{grid-template-columns:1fr}.stats{grid-template-columns:repeat(2,1fr)}}
</style></head><body>
<header>
 <div class="logo">ON</div>
 <div><h1>ONIX Railway Track Inspector</h1><div class="sub">__STATION__</div></div>
 <div class="sp"></div>
 <div class="pill"><span class="dot" id="dCam"></span>Camera</div>
 <div class="pill"><span class="dot on"></span>AI model</div>
 <div class="pill"><span class="dot" id="dNet"></span>Location</div>
 <div class="clock"><b id="clk">--:--:--</b><span class="sub" id="dt"></span></div>
</header>
<main>
 <div class="col">
  <div class="card">
   <h3>Live camera feed <span id="sess" class="sub"></span></h3>
   <div class="video">
    <img src="/video" alt="live feed">
    <div class="live"><i></i>LIVE</div><div class="fpsbadge" id="fpsb">-- FPS</div>
    <div class="alert" id="alert"></div>
   </div>
  </div>
  <div class="stats">
   <div class="card stat"><div class="s">DEFECTS FOUND</div><div class="v" id="total">0</div><div class="s" id="lastd">none yet</div></div>
   <div class="card stat"><div class="s">BATTERY<span class="tag">simulated</span></div>
     <div class="batt"><div class="ring"><svg width="74" height="74"><circle cx="37" cy="37" r="30" stroke="#22345a" stroke-width="8" fill="none"/>
     <circle id="bc" cx="37" cy="37" r="30" stroke="#2ecc71" stroke-width="8" fill="none" stroke-linecap="round" stroke-dasharray="188.5" stroke-dashoffset="0"/></svg><b id="bp">--</b></div>
     <div class="s" id="bt"></div></div></div>
   <div class="card stat"><div class="s">LOCATION</div><div class="v" style="font-size:16px" id="place">--</div><div class="s" id="coords"></div></div>
   <div class="card stat"><div class="s">INSPECTION TIME</div><div class="v" id="up">00:00</div><div class="s">this session</div></div>
  </div>
 </div>
 <div class="col">
  <div class="card">
   <h3>Detected defects <span id="cnt" class="sub"></span></h3>
   <div class="row" style="margin-bottom:12px">
    <a class="btn" href="/report">&#11015; Download PDF report</a>
    <button class="btn alt" id="snd">&#128263; Alert sound: off</button>
   </div>
   <div class="list" id="list"><div class="empty">No defects detected yet.<br>Move the robot over the track.</div></div>
  </div>
 </div>
 <div class="bottom">
  <div class="card"><h3>Defect map</h3><div id="map"></div>
   <div class="note" id="mapnote">Location is approximate (found from the network address).</div></div>
  <div class="card"><h3>Defect types</h3><div id="bars"><div class="empty">No data yet</div></div></div>
  <div class="card"><h3>System health</h3>
   <div class="kv"><span>Detection speed</span><b id="fps2">--</b></div>
   <div class="kv"><span>AI time per frame</span><b id="inf">--</b></div>
   <div class="kv"><span>CPU temperature</span><b id="temp">--</b></div>
   <div class="kv"><span>CPU load</span><b id="cpu">--</b></div>
   <div class="kv"><span>Memory used</span><b id="ram">--</b></div>
   <div class="kv"><span>Location source</span><b id="src">--</b></div>
  </div>
 </div>
</main>
<script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js"></script>
<script>
const $=id=>document.getElementById(id);
let sound=false,lastNo=0,first=true,map=null,markers=[],robot=null,ctx=null;
const pretty=s=>s.replace(/_/g,' ');
const pad=n=>String(n).padStart(2,'0');
const dur=s=>{s=Math.floor(s);const h=Math.floor(s/3600),m=Math.floor(s%3600/60);return (h?h+':':'')+pad(m)+':'+pad(s%60)};
$('snd').onclick=()=>{sound=!sound;$('snd').innerHTML=sound?'&#128266; Alert sound: on':'&#128263; Alert sound: off';
 if(sound&&!ctx)ctx=new (window.AudioContext||window.webkitAudioContext)();beep()};
function beep(){if(!sound||!ctx)return;const o=ctx.createOscillator(),g=ctx.createGain();o.frequency.value=880;o.connect(g);g.connect(ctx.destination);
 g.gain.setValueAtTime(.2,ctx.currentTime);o.start();o.stop(ctx.currentTime+.25)}
setInterval(()=>{const d=new Date();$('clk').textContent=d.toLocaleTimeString('en-GB');
 $('dt').textContent=d.toLocaleDateString('en-GB',{weekday:'short',day:'2-digit',month:'short',year:'numeric'})},500);
try{map=L.map('map').setView([0,0],2);L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; OpenStreetMap'}).addTo(map)}
catch(e){$('map').innerHTML='<div class="empty">Map needs internet on this device.</div>'}
async function status(){
 let s;try{s=await (await fetch('/status')).json()}catch(e){return}
 $('dCam').className='dot '+(s.camera_ok?'on':'off');$('dNet').className='dot '+(s.location.source.startsWith('Wi-Fi')?'on':'off');
 $('fpsb').textContent=s.fps.toFixed(1)+' FPS';$('fps2').textContent=s.fps.toFixed(1)+' FPS';
 $('inf').textContent=s.infer_ms.toFixed(0)+' ms';
 $('temp').textContent=s.cpu_temp==null?'n/a':s.cpu_temp+' °C';
 $('cpu').textContent=s.cpu==null?'n/a':s.cpu+' %';$('ram').textContent=s.ram==null?'n/a':s.ram+' %';
 $('src').textContent=s.location.source;$('up').textContent=dur(s.uptime);$('sess').textContent='';
 $('place').textContent=s.location.place;$('coords').textContent=s.location.lat.toFixed(5)+', '+s.location.lon.toFixed(5);
 const p=s.battery,col=p>50?'#2ecc71':p>25?'#f5a623':'#ff4d4f';
 $('bp').textContent=Math.round(p)+'%';$('bc').style.stroke=col;$('bc').style.strokeDashoffset=188.5*(1-p/100);
 $('bt').textContent='about '+Math.round(p*1.2)+' min left';
 $('total').textContent=s.total;$('cnt').textContent=s.total+' logged';
 const keys=Object.keys(s.counts),max=Math.max(1,...Object.values(s.counts));
 $('bars').innerHTML=keys.length?keys.map(k=>`<div class="bar"><div class="t"><span>${pretty(k)}</span><b>${s.counts[k]}</b></div><div class="b"><i style="width:${100*s.counts[k]/max}%"></i></div></div>`).join(''):'<div class="empty">No data yet</div>';
 if(map&&!robot){robot=L.circleMarker([s.location.lat,s.location.lon],{radius:9,color:'#38bdf8',fillOpacity:.7}).addTo(map).bindPopup('Robot (approx.)');map.setView([s.location.lat,s.location.lon],14)}
 else if(robot){robot.setLatLng([s.location.lat,s.location.lon])}
}
async function data(){
 let d;try{d=await (await fetch('/data')).json()}catch(e){return}
 if(d.length&&d[d.length-1].no>lastNo){
  const n=d[d.length-1];
  if(!first){const a=$('alert');a.style.display='block';a.textContent='⚠ NEW DEFECT: '+pretty(n.defect).toUpperCase()+'  '+n.confidence+'%';
   setTimeout(()=>a.style.display='none',5000);beep()}
  lastNo=n.no;
  if(map){markers.forEach(m=>m.remove());markers=d.map(x=>L.circleMarker([x.lat,x.lon],{radius:6,color:'#ff4d4f',fillOpacity:.8}).addTo(map).bindPopup('#'+x.no+' '+pretty(x.defect)))}
 }
 first=false;
 if(!d.length)return;
 $('lastd').textContent='last: '+pretty(d[d.length-1].defect);
 $('list').innerHTML=d.slice().reverse().map((x,i)=>`<div class="item">
  <a href="/snap/${x.snap}" target="_blank"><img src="/snap/${x.snap}" alt=""></a>
  <div style="min-width:0"><div class="n">#${x.no} ${pretty(x.defect)} <span class="chip">${x.confidence}%</span></div>
  <div class="m">${x.time}</div>
  <div class="m">${x.lat}, ${x.lon} &middot; <a href="https://www.google.com/maps?q=${x.lat},${x.lon}" target="_blank">map</a></div></div></div>`).join('');
}
setInterval(status,1000);setInterval(data,1000);status();data();
</script></body></html>"""


@app.route("/")
def home():
    return PAGE.replace("__STATION__", STATION)


@app.route("/video")
def video():
    return Response(stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/data")
def data():
    return jsonify(log)


@app.route("/snap/<name>")
def snap(name):
    return send_from_directory("snaps", name)


@app.route("/status")
def status():
    try:
        load = round(100 * os.getloadavg()[0] / (os.cpu_count() or 1), 1)
    except Exception:
        load = None
    return jsonify({"camera_ok": camera_ok, "fps": fps, "infer_ms": infer_ms,
                    "battery": battery["pct"], "location": location,
                    "uptime": time.time() - START, "total": len(log),
                    "counts": counts(), "cpu_temp": cpu_temp(),
                    "cpu": load, "ram": ram_percent()})


def clean(text):
    return str(text).encode("latin-1", "replace").decode("latin-1")


@app.route("/report")
def report():
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, "Track Inspection Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=11)
    pdf.cell(0, 7, clean(f"Station / route: {STATION}"), new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 7, f"Generated: {datetime.now():%d-%m-%Y %H:%M:%S}",
             new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 7, f"Total detections: {len(log)}", new_x="LMARGIN", new_y="NEXT")
    for k, v in counts().items():
        pdf.cell(0, 6, clean(f"   - {k.replace('_', ' ')}: {v}"),
                 new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    for d in list(log):
        if pdf.get_y() > 190:
            pdf.add_page()
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 7, clean(f"{d['no']}. {d['defect'].replace('_', ' ')} - "
                             f"{d['confidence']}% - {d['time']}"),
                 new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", size=10)
        pdf.cell(0, 6, clean(f"GPS: {d['lat']}, {d['lon']} ({d['source']}) - "
                             f"https://www.google.com/maps?q={d['lat']},{d['lon']}"),
                 new_x="LMARGIN", new_y="NEXT")
        pdf.image(os.path.join("snaps", d["snap"]), w=90)
        pdf.ln(4)
    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(0, 5, "Location is approximate (network based). Confidence is "
                         "the model's score, not the severity of the defect.")
    return send_file(io.BytesIO(bytes(pdf.output())), mimetype="application/pdf",
                     as_attachment=True, download_name="track_report.pdf")


if __name__ == "__main__":
    threading.Thread(target=camera_loop, daemon=True).start()
    threading.Thread(target=location_loop, daemon=True).start()
    threading.Thread(target=battery_loop, daemon=True).start()
    app.run(host="0.0.0.0", port=5000, threaded=True)

