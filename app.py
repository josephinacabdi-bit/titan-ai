from flask import Flask, jsonify, request
from flask_cors import CORS

# Hubi inaad ku darto flask-cors gudaha requirements.txt
app = Flask(__name__)
CORS(app)  # Tan ayaa u ogolaanaysa Website-ka inuu la hadlo AI-ga

# 1. Endpoint-ka xaqiijinaya in AI-gu LIVE yahay + Xogta 10-ka Model
@app.route('/api/status', methods=['GET'])
def get_ai_status():
    return jsonify({
        "status": "LIVE",
        "account": {
            "uid": "8492041",          # Halkan gelin variabel-ka UID-gaaga
            "balance": 24850.00,       # Halkan gelin variabel-ka Balance-ka Bybit
            "daily_pnl": 1420.50,
            "win_ratio": 87.4
        },
        "setup": {
            "pair": "BTC/USDT",
            "progress": 80,
            "found": [
                "Market Structure Shift (BOS)",
                "Liquidity Sweep (15m Low)",
                "Order Block + FVG Alignment",
                "Volume Spike Confirmation"
            ],
            "missing": "5m Bullish Momentum Candle"
        },
        "models": [
            {"name": "Model 01: SMC OrderBlock", "status": "ACTIVE", "win": "89%", "task": "Scanning 15m OB"},
            {"name": "Model 02: Liquidity Sweep", "status": "ACTIVE", "win": "91%", "task": "Found BSL Sweep"},
            {"name": "Model 03: FVG Sniper", "status": "ACTIVE", "win": "86%", "task": "Measuring Imbalance"},
            {"name": "Model 04: London Breakout", "status": "SLEEPING", "win": "82%", "task": "Waiting Session"},
            {"name": "Model 05: NY Momentum", "status": "ACTIVE", "win": "88%", "task": "Tracking Volume"},
            {"name": "Model 06: Whale Tracker", "status": "ACTIVE", "win": "90%", "task": "Bybit Orderbook"},
            {"name": "Model 07: RSI Divergence", "status": "SLEEPING", "win": "79%", "task": "No Divergence"},
            {"name": "Model 08: EMA Ribbon AI", "status": "ACTIVE", "win": "85%", "task": "Bullish Cross"},
            {"name": "Model 09: Volatility Guard", "status": "ACTIVE", "win": "93%", "task": "Filtering Noise"},
            {"name": "Model 10: News Sentiment", "status": "SLEEPING", "win": "84%", "task": "Low Impact News"}
        ]
    }), 200

# 2. Endpoint-ka qabanaya Bybit API si Copy Trade loogu sameeyo
@app.route('/api/connect-bybit', methods=['POST'])
def connect_bybit():
    data = request.get_json()
    uid = data.get("uid")
    api_key = data.get("apiKey")
    api_secret = data.get("apiSecret")

    if not api_key or not api_secret:
        return jsonify({"error": "API Key iyo Secret waa qasab"}), 400

    # FIIRO GAAR AH OO DHANKA AMNIGA AH:
    # Marna ha ku kaydin API Secret ama Passwords iyagoo qoraal cad ah (Plaintext).
    # Halkan ku xir function-kaaga Copy-Trade ee Bybit.
    
    return jsonify({"message": "Bybit API si guul leh ayaa loogu xiray AI-ga!"}), 200
