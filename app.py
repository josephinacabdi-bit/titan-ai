import os
import time
import json
import requests
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

app = Flask(__name__, static_folder='.')
CORS(app)

# Link-ga dhabta ah ee AI-gaaga
DEFAULT_AI_URL = "https://titan-v-103.onrender.com"
VISITORS_FILE = "visitors_log.json"

def load_visitors():
    if os.path.exists(VISITORS_FILE):
        try:
            with open(VISITORS_FILE, "r") as f:
                return json.load(f)
        except:
            return []
    return []

def save_visitor(data):
    logs = load_visitors()
    logs.insert(0, data)
    with open(VISITORS_FILE, "w") as f:
        json.dump(logs[:200], f)

# 1. Furitaanka Website-ka
@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

# 2. Xiriirka Tooska ah ee AI-gaaga (100% Real Data Fetcher)
@app.route('/api/live-ai', methods=['POST'])
def fetch_live_ai():
    req_data = request.get_json() or {}
    target_url = req_data.get('url', DEFAULT_AI_URL).rstrip('/')
    
    # Waddooyinka suurtagalka ah ee AI-gaagu xogta ka soo diro
    endpoints_to_try = ['/api/status', '/status', '/data', '/api/data', '/']
    
    start_time = time.time()
    last_response_text = ""
    http_code = None
    is_online = False
    ai_json = None

    for ep in endpoints_to_try:
        try:
            res = requests.get(f"{target_url}{ep}", timeout=6)
            ping_ms = int((time.time() - start_time) * 1000)
            http_code = res.status_code
            is_online = True
            last_response_text = res.text[:1500]
            
            # Isku day inaad ka soo saarto JSON dhab ah haddii AI-gu soo diray
            try:
                parsed = res.json()
                if isinstance(parsed, dict):
                    ai_json = parsed
                    break
            except:
                pass
        except requests.exceptions.RequestException as e:
            last_response_text = str(e)

    if not is_online:
        return jsonify({
            "online": False,
            "ping_ms": 0,
            "raw": f"AI Server ({target_url}) waa OFFLINE ama wuu damay.\nError: {last_response_text}",
            "ai_data": None
        }), 200

    return jsonify({
        "online": True,
        "http_code": http_code,
        "ping_ms": ping_ms,
        "raw": last_response_text,
        "ai_data": ai_json
    }), 200

# 3. Gudbinta Tooska ah ee Bybit API -> AI-gaaga Render
@app.route('/api/forward-bybit', methods=['POST'])
def forward_bybit():
    data = request.get_json() or {}
    target_url = data.get('aiUrl', DEFAULT_AI_URL).rstrip('/')
    payload = {
        "exchange": "BYBIT",
        "uid": data.get("uid"),
        "apiKey": data.get("apiKey"),
        "apiSecret": data.get("apiSecret")
    }

    # Isku day inaad u gudbiso AI-gaaga Render
    forwarded = False
    ai_reply = ""
    for ep in ['/api/connect-bybit', '/connect', '/api/keys', '/webhook']:
        try:
            r = requests.post(f"{target_url}{ep}", json=payload, timeout=6)
            if r.status_code < 500:
                forwarded = True
                ai_reply = r.text[:300]
                break
        except Exception as e:
            ai_reply = str(e)

    return jsonify({
        "success": True,
        "forwarded_to_ai": forwarded,
        "ai_reply": ai_reply
    }), 200

# 4. Kaydinta & Soo Bandhigidda Dadka Soo Booqda (Dhammaan Mobaaylada)
@app.route('/api/visitors', methods=['GET', 'POST', 'DELETE'])
def handle_visitors():
    if request.method == 'POST':
        v = request.get_json() or {}
        v['ip'] = request.headers.get('X-Forwarded-For', request.remote_addr)
        save_visitor(v)
        return jsonify({"saved": True}), 200
    
    if request.method == 'DELETE':
        if os.path.exists(VISITORS_FILE):
            os.remove(VISITORS_FILE)
        return jsonify({"cleared": True}), 200

    return jsonify(load_visitors()), 200

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)
