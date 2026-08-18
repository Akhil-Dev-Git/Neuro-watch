from flask import Flask, render_template_string, Response, send_from_directory, session, redirect, url_for
from werkzeug.utils import secure_filename
import os
import cv2
import sys
import threading
import time
import numpy as np
try:
    from yolo_tracker import ActivityTrackerEngine
except ImportError:
    print("Error: Could not import YOLO tracker. Did ultralytics install correctly?")
    sys.exit(1)

app = Flask(__name__)
app.secret_key = 'neurowatch_secure_secret_hash_key'

from auth_routes import auth_bp, login_required
app.register_blueprint(auth_bp)

engine = ActivityTrackerEngine()

class CameraStream:
    """Threaded camera reader — safely keeps OpenCV on one thread to prevent MacOS segfaults."""
    def __init__(self, src=0):
        self.src = src
        self.cap = None
        self.lock = threading.Lock()
        self.ret = False
        self.frame = None
        self.running = False
        self.thread = None

    def start(self):
        # Wait for any previous thread cleanup
        if self.thread and self.thread.is_alive():
            self.running = False
            self.thread.join(timeout=2.0)
            
        with self.lock:
            if not self.running:
                self.running = True
                self.thread = threading.Thread(target=self._reader, daemon=True)
                self.thread.start()

    def stop(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            try:
                self.thread.join(timeout=1.5)
            except Exception:
                pass
        with self.lock:
            self.ret = False
            self.frame = None

    def _reader(self):
        # HARDWARE INITIALIZATION MUST BE ON THIS THREAD ONLY
        # Using AVFoundation backend explicitly for macOS hardware access
        self.cap = cv2.VideoCapture(self.src, cv2.CAP_AVFOUNDATION)
        if not self.cap.isOpened():
            print(f"ERROR: Could not open camera source {self.src}. Check permissions or index.")
        else:
            print(f"SUCCESS: Camera source {self.src} opened successfully.")
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        while self.running:
            if self.cap and self.cap.isOpened():
                ret, frame = self.cap.read()
                with self.lock:
                    if self.running:
                        self.ret, self.frame = ret, frame
            else:
                time.sleep(0.05)
                
        # HARDWARE RELEASE MUST BE ON THIS THREAD ONLY
        if self.cap:
            self.cap.release()
            self.cap = None
    def read(self):
        with self.lock:
            if not self.running or not self.ret or self.frame is None:
                return False, None
            return self.ret, self.frame.copy()

cam = CameraStream(0)
# Camera starts entirely OFF by default. No hardware access is claimed.
camera_active = False


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>NeuroWatch Health &mdash; Smart Monitoring</title>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
    <style>
        *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
        :root {
            --bg: #0b0f1a;
            --card-bg: rgba(22, 28, 48, 0.7);
            --accent: #00d2ff;
            --accent-pink: #ff4b91;
            --accent-green: #00e096;
            --text: #ffffff;
            --text-dim: #94a3b8;
            --border: rgba(255, 255, 255, 0.08);
            --glow-cyan: 0 0 20px rgba(0, 210, 255, 0.3);
            --glow-pink: 0 0 20px rgba(255, 75, 145, 0.3);
        }
        body {
            background-color: var(--bg);
            background-image: radial-gradient(circle at 50% 10%, rgba(0, 210, 255, 0.05), transparent 60%);
            color: var(--text);
            font-family: 'Outfit', sans-serif;
            min-height: 100vh;
            overflow-x: hidden;
            padding-bottom: 50px;
        }
        .header {
            display: flex; align-items: center; justify-content: space-between;
            padding: 24px 40px; border-bottom: 1px solid var(--border);
            backdrop-filter: blur(20px); position: sticky; top: 0; z-index: 100;
        }
        .logo { display: flex; align-items: center; gap: 12px; font-weight: 700; font-size: 22px; color: var(--accent); }
        .logo-icon { width: 36px; height: 36px; background: linear-gradient(135deg, var(--accent), #3a7bd5); border-radius: 10px; display: flex; align-items: center; justify-content: center; color: white; box-shadow: var(--glow-cyan); }
        
        .user-info { display: flex; align-items: center; gap: 15px; }
        .user-tag { background: rgba(255,255,255,0.05); padding: 6px 14px; border-radius: 20px; font-size: 14px; border: 1px solid var(--border); }
        .logout-btn { color: var(--accent-pink); text-decoration: none; font-weight: 600; font-size: 14px; margin-left:10px; }

        .dashboard-container { max-width: 1400px; margin: 30px auto; padding: 0 24px; display: grid; grid-template-columns: 1fr 380px; gap: 30px; }
        @media (max-width: 1100px) { .dashboard-container { grid-template-columns: 1fr; } }

        /* Summary Row */
        .metrics-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 20px; margin-bottom: 30px; }
        @media (max-width: 800px) { .metrics-grid { grid-template-columns: repeat(2, 1fr); } }
        
        .metric-card {
            background: var(--card-bg); border: 1px solid var(--border); border-radius: 24px;
            padding: 24px; position: relative; overflow: hidden; backdrop-filter: blur(16px);
            transition: transform 0.3s, border-color 0.3s;
        }
        .metric-card:hover { transform: translateY(-5px); border-color: rgba(0, 210, 255, 0.4); }
        .metric-label { font-size: 13px; color: var(--text-dim); text-transform: uppercase; letter-spacing: 1px; margin-bottom: 10px; display: block; }
        .metric-value { font-size: 32px; font-weight: 700; margin-bottom: 5px; font-family: 'JetBrains Mono'; }
        .metric-unit { font-size: 14px; color: var(--text-dim); }
        .metric-icon { position: absolute; right: 20px; top: 20px; font-size: 28px; opacity: 0.8; }
        .metric-progress { height: 6px; background: rgba(255,255,255,0.05); border-radius: 10px; margin-top: 15px; position: relative; overflow: hidden; }
        .metric-fill { height: 100%; width: 0%; border-radius: 10px; transition: width 1s ease-out; }

        /* Colors */
        .cyan { color: var(--accent); }
        .cyan-bg { background: var(--accent); box-shadow: var(--glow-cyan); }
        .pink { color: var(--accent-pink); }
        .pink-bg { background: var(--accent-pink); box-shadow: var(--glow-pink); }
        .green { color: var(--accent-green); }
        .green-bg { background: var(--accent-green); box-shadow: 0 0 20px rgba(0, 224, 150, 0.3); }

        /* Camera Feed View */
        .video-box { 
            background: var(--card-bg); border: 1px solid var(--border); border-radius: 30px; overflow: hidden;
            backdrop-filter: blur(20px); box-shadow: 0 20px 50px rgba(0,0,0,0.3); position: relative;
        }
        .video-header { 
            padding: 20px 30px; display: flex; align-items: center; justify-content: space-between;
            border-bottom: 1px solid var(--border);
        }
        .feed-img { width: 100%; aspect-ratio: 4/3; object-fit: cover; filter: brightness(1.1) contrast(1.1); background: #000; }
        .video-overlay { 
            position: absolute; inset: 0; background: rgba(0,0,0,0.4); 
            display: flex; flex-direction: column; align-items: center; justify-content: center;
            z-index: 5; transition: opacity 0.5s;
        }
        .video-overlay.hidden { opacity: 0; pointer-events: none; }
        
        .start-btn { 
            background: var(--accent); color: #000; border: none; padding: 18px 40px; border-radius: 50px;
            font-weight: 700; font-size: 18px; cursor: pointer; transition: 0.3s; box-shadow: var(--glow-cyan);
            display: flex; align-items: center; gap: 10px;
        }
        .start-btn:hover { transform: scale(1.05); filter: brightness(1.1); }
        .stop-btn {
            background: rgba(255,75,145,0.15); color: var(--accent-pink); border: 1px solid var(--accent-pink);
            padding: 8px 18px; border-radius: 20px; font-weight: 600; cursor: pointer; font-size: 13px;
        }

        /* Sidebar: Right panel */
        .sidebar { display: flex; flex-direction: column; gap: 24px; }
        .panel-card { 
            background: var(--card-bg); border: 1px solid var(--border); border-radius: 24px; padding: 24px;
            backdrop-filter: blur(16px);
        }
        .panel-title { font-size: 16px; font-weight: 600; margin-bottom: 20px; display: flex; align-items: center; gap: 10px; color: var(--text-dim); }
        
        /* Pulse Animation for HR */
        .hr-pulse { animation: pulse 1s infinite alternate; }
        @keyframes pulse { from { transform: scale(1); opacity: 0.8; } to { transform: scale(1.15); opacity: 1; } }

        /* Activity List */
        .activity-row { 
            display: flex; align-items: center; justify-content: space-between; 
            padding: 14px 18px; background: rgba(255,255,255,0.03); border-radius: 16px;
            margin-bottom: 10px; border: 1px solid transparent; transition: 0.2s;
        }
        .activity-row.active { border-color: var(--accent); background: rgba(0, 210, 255, 0.08); }
        .activity-info { display: flex; align-items: center; gap: 12px; }
        .activity-dot { width: 8px; height: 8px; border-radius: 50%; }
        .activity-name { font-size: 15px; font-weight: 500; }
        .activity-tag { font-size: 11px; background: rgba(255,255,255,0.1); padding: 3px 8px; border-radius: 6px; color: var(--text-dim); }

        /* Stats History */
        .stats-list { display: flex; flex-direction: column; gap: 12px; }
        .stat-item { display: flex; justify-content: space-between; font-size: 14px; }
        .stat-bar-container { height: 4px; background: rgba(255,255,255,0.05); flex: 1; margin: 8px 15px 0 0; border-radius: 10px; overflow: hidden; }
        .stat-bar-fill { height: 100%; background: var(--accent); width: 0; transition: width 0.5s; }

        .btn-view-all { 
            display: block; width: 100%; text-align: center; padding: 12px;
            background: rgba(255,255,255,0.05); color: var(--text-dim); text-decoration: none;
            border-radius: 16px; font-weight: 600; font-size: 14px; margin-top: 15px;
        }
    </style>
</head>
<body>
    <header class="header">
        <div class="logo">
            <div class="logo-icon">&#128142;</div>
            <span>NeuroWatch Pro</span>
        </div>
        <div class="user-info">
            <div class="user-tag">&#128100;&nbsp; {{ session.get('user_name', 'User') }}</div>
            <a href="/logout" class="logout-btn">Log out</a>
        </div>
    </header>

    <main class="dashboard-container">
        <!-- Left: Monitoring -->
        <div class="main-content">
            <!-- Fitness Stats Row -->
            <div class="metrics-grid">
                <!-- Steps -->
                <div class="metric-card">
                    <span class="metric-icon">&#128099;</span>
                    <span class="metric-label">Steps Today</span>
                    <div class="metric-value cyan" id="statSteps">0</div>
                    <span class="metric-unit">Goal: 10,000</span>
                    <div class="metric-progress"><div class="metric-fill cyan-bg" id="fillSteps" style="width: 0%"></div></div>
                </div>
                <!-- Calories -->
                <div class="metric-card">
                    <span class="metric-icon">&#128293;</span>
                    <span class="metric-label">Calories Burned</span>
                    <div class="metric-value pink" id="statCals">0</div>
                    <span class="metric-unit">kcal total</span>
                    <div class="metric-progress"><div class="metric-fill pink-bg" id="fillCals" style="width: 0%"></div></div>
                </div>
                <!-- Heart Rate -->
                <div class="metric-card">
                    <span class="metric-icon pink hr-pulse">&#128150;</span>
                    <span class="metric-label">Live Heart Rate</span>
                    <div class="metric-value pink" id="statHR">--</div>
                    <span class="metric-unit">BPM Estimate</span>
                </div>
                <!-- Active Time -->
                <div class="metric-card">
                    <span class="metric-icon cyan">&#9201;</span>
                    <span class="metric-label">Active Minutes</span>
                    <div class="metric-value green" id="statMins">0</div>
                    <span class="metric-unit">min of exercise</span>
                    <div class="metric-progress"><div class="metric-fill green-bg" id="fillMins" style="width: 0%"></div></div>
                </div>
            </div>

            <!-- Video Feed Panel -->
            <div class="video-box">
                <div class="video-header">
                    <span style="font-size: 15px; font-weight: 600; display:flex; align-items:center; gap:8px;">
                        &#127909;&nbsp; Camera Surveillance System
                        <span id="camStatus" style="font-size:11px; color:var(--text-dim); background:rgba(255,255,255,0.08); padding:4px 10px; border-radius:20px;">INACTIVE</span>
                    </span>
                    <button id="stopBtn" class="stop-btn" style="display:none;" onclick="toggleCamera()">Stop Camera</button>
                </div>
                <div style="position:relative;">
                    <img class="feed-img" id="feedImg" src="" />
                    <div class="video-overlay" id="videoOverlay">
                        <button class="start-btn" onclick="toggleCamera()">
                            <span>&#9654;</span> Start Activity Monitoring
                        </button>
                        <p style="margin-top:20px; color:var(--text-dim); font-size:14px;">Real-time pose assessment & health metric calculation</p>
                    </div>
                </div>
                <div style="padding: 15px 30px; display:flex; justify-content:space-between; font-size:12px; color:var(--text-dim);">
                    <span id="resTag">Ready</span>
                    <span>AI Model: MobileNetV2 Pose &middot; 30 FPS Opt.</span>
                </div>
            </div>
        </div>

        <!-- Right: Activity & Details -->
        <div class="sidebar">
            <div class="panel-card">
                <div class="panel-title">&#129504; Live Activity Log</div>
                <div id="activityContainer">
                    <div class="activity-row" id="act-standing"><div class="activity-info"><div class="activity-dot" style="background:var(--accent-green)"></div><span class="activity-name">Standing</span></div><span class="activity-tag">Posture</span></div>
                    <div class="activity-row" id="act-walking"><div class="activity-info"><div class="activity-dot" style="background:var(--accent)"></div><span class="activity-name">Walking</span></div><span class="activity-tag">Motion</span></div>
                    <div class="activity-row" id="act-running"><div class="activity-info"><div class="activity-dot" style="background:var(--accent-pink)"></div><span class="activity-name">Running</span></div><span class="activity-tag">Motion</span></div>
                    <div class="activity-row" id="act-sitting"><div class="activity-info"><div class="activity-dot" style="background:#5a61ff"></div><span class="activity-name">Sitting</span></div><span class="activity-tag">Posture</span></div>
                    <div class="activity-row" id="act-cycling"><div class="activity-info"><div class="activity-dot" style="background:#00d2ff"></div><span class="activity-name">Cycling</span></div><span class="activity-tag">Active</span></div>
                    <div class="activity-row" id="act-drinkingv"><div class="activity-info"><div class="activity-dot" style="background:#fbbf24"></div><span class="activity-name">Drinking</span></div><span class="activity-tag">Reflex</span></div>
                </div>
            </div>

            <div class="panel-card">
                <div class="panel-title">&#128200; Today's Breakdown</div>
                <div id="statsDetailsList" class="stats-list">
                    <div style="text-align:center; padding:20px; color:var(--text-dim); font-size:13px;">No activity logged yet today.</div>
                </div>
                <a href="/view" class="btn-view-all">View Precision Captures</a>
            </div>

            <div class="panel-card" style="border-color: rgba(255,75,145,0.15);">
                <div class="panel-title pink">&#9888; Fatigue Alert</div>
                <p id="fatigueMsg" style="font-size:13px; color:var(--text-dim); line-height:1.6;">AI is monitoring your sitting duration. Please stand up regularly to maintain health.</p>
                <div style="margin-top:10px; font-weight:700; font-size:12px;" id="fatigueTimer">Timer: 0s</div>
            </div>
        </div>
    </main>

    <script>
        let cameraActive = false;
        
        function toggleCamera() {
            fetch('/camera/toggle', { method: 'POST' })
            .then(res => res.json())
            .then(data => {
                cameraActive = data.active;
                updateUIVisibility();
            });
        }

        function updateUIVisibility() {
            const overlay = document.getElementById('videoOverlay');
            const feed = document.getElementById('feedImg');
            const stopBtn = document.getElementById('stopBtn');
            const resTag = document.getElementById('resTag');
            const camStatus = document.getElementById('camStatus');

            if (cameraActive) {
                overlay.classList.add('hidden');
                feed.src = '/video_feed?t=' + Date.now();
                stopBtn.style.display = 'block';
                resTag.textContent = '640 x 480 @ 30fps';
                camStatus.textContent = 'LIVE STREAMING';
                camStatus.style.background = 'rgba(0, 224, 150, 0.1)';
                camStatus.style.color = 'var(--accent-green)';
            } else {
                overlay.classList.remove('hidden');
                feed.src = '';
                stopBtn.style.display = 'none';
                resTag.textContent = 'Ready';
                camStatus.textContent = 'INACTIVE';
                camStatus.style.background = 'rgba(255,255,255,0.08)';
                camStatus.style.color = 'var(--text-dim)';
            }
        }

        // --- DASHBOARD POLLING ---
        async function fetchHealthStats() {
            if (!cameraActive && Math.random() > 0.1) return; // Reduce poll when off but keep fresh stats
            
            try {
                const res = await fetch('/health_stats');
                const data = await res.json();
                
                // Update Summary
                const steps = data.summary.steps;
                const cals = data.summary.calories;
                const mins = data.summary.active_mins;
                const hr = data.summary.hr;

                document.getElementById('statSteps').textContent = steps.toLocaleString();
                document.getElementById('statCals').textContent = cals;
                document.getElementById('statMins').textContent = mins;
                document.getElementById('statHR').textContent = hr > 0 ? hr : '--';

                // Update Progress Bars
                document.getElementById('fillSteps').style.width = Math.min((steps / 10000) * 100, 100) + '%';
                document.getElementById('fillCals').style.width = Math.min((cals / 2500) * 100, 100) + '%';
                document.getElementById('fillMins').style.width = Math.min((mins / 60) * 100, 100) + '%';

                // Update Breakdown List
                const list = document.getElementById('statsDetailsList');
                if (data.details.length > 0) {
                    list.innerHTML = '';
                    data.details.sort((a,b) => b.duration_seconds - a.duration_seconds).forEach(item => {
                        const row = document.createElement('div');
                        row.className = 'stats-list-item';
                        row.style.marginBottom = '12px';
                        
                        const mins = (item.duration_seconds / 60).toFixed(1);
                        const pct = Math.min((item.duration_seconds / 3600) * 100, 100);
                        
                        row.innerHTML = `
                            <div style="display:flex; justify-content:space-between; font-size:13px; margin-bottom:5px;">
                                <span>${item.activity}</span>
                                <span style="font-weight:600;">${mins} min</span>
                            </div>
                            <div style="height:4px; background:rgba(255,255,255,0.05); border-radius:10px;">
                                <div style="height:100%; width:${pct}%; background:var(--accent); border-radius:10px;"></div>
                            </div>
                        `;
                        list.appendChild(row);
                    });
                }
            } catch (e) {
                console.error("Health poll error:", e);
            }
        }

        async function fetchActivePose() {
            if (!cameraActive) return;
            try {
                const res = await fetch('/activity_data');
                const data = await res.json();
                const active = data.activities.map(a => a.toLowerCase().replace(' ',''));
                
                document.querySelectorAll('.activity-row').forEach(row => {
                    const id = row.id.replace('act-','');
                    if (active.some(a => a.includes(id))) {
                        row.classList.add('active');
                    } else {
                        row.classList.remove('active');
                    }
                });
            } catch (e) {}
        }

        setInterval(fetchHealthStats, 2000);
        setInterval(fetchActivePose, 1000);
    </script>
</body>
</html>"""


@app.route('/')
@login_required
def index():
    # Enforce profile completion before allowing dash access
    if not session.get('profile_completed'):
        return redirect('/profile_upload')
    return render_template_string(HTML_TEMPLATE)

@app.route('/camera/toggle', methods=['POST'])
@login_required
def camera_toggle():
    global camera_active
    camera_active = not camera_active
    if camera_active:
        cam.start()
    else:
        cam.stop()
    return {'active': camera_active}

@app.route('/activity_data')
@login_required
def activity_data():
    results = []
    # Use lock for thread-safe access to engine peoples
    with engine_lock:
        for pid, person in engine.people.items():
            if person.current_activity != "Unknown":
                results.append(person.current_activity)
    return {'activities': list(set(results))}

@app.route('/health_stats')
@login_required
def health_stats():
    from db_handler import get_overall_summary, get_daily_stats
    uid = session.get('user_id')
    summary = get_overall_summary(uid)
    details = get_daily_stats(uid)
    
    # Calculate simulated metrics
    active_mins = int(summary['total_duration'] / 60)
    
    # Simple Heart Rate heuristic based on activity
    current_hr = 0
    with engine_lock:
        top_activity = "None"
        for p in engine.people.values():
            if p.current_activity != "Unknown":
                top_activity = p.current_activity.lower()
                break
        
        hr_map = {"running": 145, "walking": 95, "sitting": 68, "standing": 75, "cycling": 130, "dancing": 120}
        base_hr = hr_map.get(top_activity, 70)
        import random
        current_hr = int(base_hr + random.uniform(-3, 3)) if top_activity != "None" else 0

    return {
        "summary": {
            "steps": int(summary['total_steps']),
            "calories": int(summary['total_calories']),
            "active_mins": active_mins,
            "hr": current_hr
        },
        "details": details
    }

engine_lock = threading.Lock()

@app.route('/video_feed')
@login_required
def video_feed():
    def gen(user_id):
        blank = None
        while True:
            if not camera_active:
                # Send a solid dark frame while paused
                if blank is None:
                    blank = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.putText(blank, 'Camera Off', (220, 248),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 60, 60), 2)
                ok, buf = cv2.imencode('.jpg', blank)
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
                time.sleep(0.25)
                continue
            ret, frame = cam.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue
            frame = cv2.flip(frame, 1)
            with engine_lock:
                annotated = engine.process_frame(frame, user_id=user_id)
            ok, buf = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                continue
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
    uid = session.get('user_id')
    return Response(gen(uid), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/saved_precisions/<path:filename>')
def custom_static(filename):
    return send_from_directory('saved_precisions', filename)

@app.route('/delete_precision/<filename>', methods=['POST'])
@login_required
def delete_precision(filename):
    try:
        path = os.path.join('saved_precisions', secure_filename(filename))
        if os.path.exists(path):
            os.remove(path)
    except Exception as e:
        pass
    return redirect(url_for('view_precisions'))

@app.route('/delete_all_precisions', methods=['POST'])
@login_required
def delete_all_precisions():
    try:
        if os.path.exists('saved_precisions'):
            import shutil
            for f in os.listdir('saved_precisions'):
                path = os.path.join('saved_precisions', f)
                if os.path.isfile(path):
                    os.remove(path)
    except Exception as e:
        pass
    return redirect(url_for('view_precisions'))

VIEW_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Saved Precisions (>95%)</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap" rel="stylesheet">
    <style>
        body { font-family: 'Inter', sans-serif; background: #080c14; color: #fff; padding: 20px; }
        h1 { margin-bottom: 20px; color: #3b82f6; }
        .gallery { display: flex; flex-wrap: wrap; gap: 20px; }
        .card { background: rgba(15, 23, 42, 0.85); border: 1px solid rgba(99, 179, 237, 0.12); border-radius: 12px; padding: 10px; text-align: center; }
        .card img { max-width: 250px; border-radius: 8px; }
        .card p { margin-top: 10px; font-size: 14px; color: #e2e8f0; }
        .back-btn { display: inline-block; margin-bottom: 20px; color: #06b6d4; text-decoration: none; font-weight: 600; }
        .back-btn:hover { text-decoration: underline; }
    </style>
</head>
<body>
    <div style="display:flex; justify-content:space-between; align-items:center;">
        <a href="/" class="back-btn">&larr; Back to Dashboard</a>
        <form action="/delete_all_precisions" method="POST" onsubmit="return confirm('Are you sure you want to delete ALL saved precisions?');">
            <button type="submit" style="background:#ef4444; color:white; border:none; padding:10px 20px; border-radius:10px; cursor:pointer; font-weight:bold;">Delete All Precisions</button>
        </form>
    </div>
    <h1>Saved Highly Accurate Precisions (>95%)</h1>
    <div class="gallery">
        {% for img in images %}
        <div class="card">
            <img src="/saved_precisions/{{ img }}" alt="{{ img }}" />
            <p>{{ img }}</p>
            <form action="/delete_precision/{{ img }}" method="POST" style="margin-top:10px;">
                <button type="submit" style="background:#ef4444; color:white; border:none; padding:6px 12px; border-radius:6px; cursor:pointer;">Delete</button>
            </form>
        </div>
        {% else %}
        <p>No saved precisions yet.</p>
        {% endfor %}
    </div>
</body>
</html>
"""

@app.route('/view')
@login_required
def view_precisions():
    if not os.path.exists('saved_precisions'):
        images = []
    else:
        images = [f for f in os.listdir('saved_precisions') if f.endswith('.jpg')]
        # Sort by creation time (descending)
        images.sort(key=lambda x: os.path.getmtime(os.path.join('saved_precisions', x)), reverse=True)
    return render_template_string(VIEW_HTML, images=images)


if __name__ == "__main__":
    print("-" * 50)
    print("STARTING YOLOv8 LOCALHOST SERVER")
    print("Open http://localhost:8080 in your browser.")
    print("-" * 50)
    app.run(host='0.0.0.0', port=8080, debug=False, threaded=True)
