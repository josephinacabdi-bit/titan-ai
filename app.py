import os
import re
import sys
import json
import time
import hmac
import random
import hashlib
import smtplib
import threading
import traceback
from email.message import EmailMessage
from datetime import datetime, timezone
import numpy as np
import requests
from flask import Flask, jsonify, request
from flask_cors import CORS

# XALKA PICKLE "_loss" EE PYTHON 3.14 & SCIKIT-LEARN
import sklearn._loss
try:
    from sklearn._loss import _loss as _sk_c_loss
    for _attr in dir(sklearn._loss):
        if not hasattr(_sk_c_loss, _attr):
            try:
                setattr(_sk_c_loss, _attr, getattr(sklearn._loss, _attr))
            except Exception:
                pass
    sys.modules["_loss"] = _sk_c_loss
except Exception:
    sys.modules["_loss"] = sklearn._loss

from titan_v61_live_engine import TitanV61LiveEngine

app = Flask(__name__)
CORS(app)

engine = TitanV61LiveEngine(bundle_path="titan_v61_10_models_bundle.pkl")

DNA_LIST = []
DNA_AVG_WR = 61.85
try:
    with open("elite_30_xray_dna_config.json", "r") as f:
        DNA_LIST = json.load(f)
        if DNA_LIST:
            DNA_AVG_WR = round(
                sum(float(x.get("Win_Rate_Pct", 60.0)) for x in DNA_LIST) / len(DNA_LIST), 2
            )
except Exception:
    pass

BYBIT_API_KEY = os.environ.get("BYBIT_API_KEY", "").strip()
BYBIT_API_SECRET = os.environ.get("BYBIT_API_SECRET", "").strip()
DEFAULT_LEVERAGE = int(os.environ.get("DEFAULT_LEVERAGE", "3"))
MAX_OPEN_TRADES = int(os.environ.get("MAX_OPEN_TRADES", "5"))
SCAN_INTERVAL_SECONDS = int(os.environ.get("SCAN_INTERVAL_SECONDS", "45"))

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "").strip()

GMAIL_USER = os.environ.get("GMAIL_USER", "").strip()
GMAIL_APP_PASSWORD = os.environ.get("GMAIL_APP_PASSWORD", "").strip()

GATE_PASS = os.environ.get("GATE_PASS", "PS15MA").strip().upper()
ADMIN_PASS = os.environ.get("ADMIN_PASS", "MAPS15").strip().upper()

PENDING_OTPS = {}
VISITORS_LOG = []
CONNECTED_BYBIT_ACCOUNTS = []


def send_telegram(msg: str):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "HTML"}, timeout=10)
    except Exception:
        pass


def send_gmail_otp(to_email: str, otp_code: str) -> bool:
    if not GMAIL_USER or not GMAIL_APP_PASSWORD:
        return False
    try:
        msg = EmailMessage()
        msg["Subject"] = f"TITAN AI - Verification Code: {otp_code}"
        msg["From"] = GMAIL_USER
        msg["To"] = to_email
        msg.set_content(f"Code-kaaga xaqiijinta TITAN AI waa: {otp_code}")
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=10) as smtp:
            smtp.login(GMAIL_USER, GMAIL_APP_PASSWORD)
            smtp.send_message(msg)
        return True
    except Exception as e:
        print(f"[WARN] Gmail SMTP error: {e}")
        return False


class BybitV5Executor:
    def __init__(self, api_key="", api_secret=""):
        self.api_key = api_key
        self.api_secret = api_secret
        self.base_url = "https://api.bybit.com"

    def is_ready(self) -> bool:
        return bool(self.api_key and self.api_secret)

    def _request(self, method: str, path: str, params: dict = None, key: str = None, secret: str = None):
        k = key or self.api_key
        s = secret or self.api_secret
        if not k or not s:
            return {"retCode": -1, "retMsg": "Missing keys"}
        ts = str(int(time.time() * 1000))
        recv_window = "10000"
        if method == "GET":
            query = "&".join([f"{k_}={v_}" for k_, v_ in sorted((params or {}).items())])
            payload = ts + k + recv_window + query
            url = f"{self.base_url}{path}" + (f"?{query}" if query else "")
            body_str = None
        else:
            body_str = json.dumps(params or {})
            payload = ts + k + recv_window + body_str
            url = f"{self.base_url}{path}"

        sign = hmac.new(s.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
        headers = {
            "X-BAPI-API-KEY": k,
            "X-BAPI-TIMESTAMP": ts,
            "X-BAPI-RECV-WINDOW": recv_window,
            "X-BAPI-SIGN": sign,
            "Content-Type": "application/json",
        }
        r = requests.request(method, url, headers=headers, data=body_str, timeout=12)
        return r.json()

    def verify_and_fetch_full_account(self, key: str = None, secret: str = None):
        k = key or self.api_key
        s = secret or self.api_secret
        if not k or not s:
            return {"ok": False, "status": "WAITING"}

        try:
            info = self._request("GET", "/v5/user/query-api", {}, k, s)
            if info.get("retCode") != 0:
                return {"ok": False, "status": "CANCEL", "error": info.get("retMsg", "Invalid API Key")}

            res_info = info.get("result", {})
            uid = str(res_info.get("userID", "Connected"))
            acct_label = f"Bybit UID #{uid}"

            balance = 0.0
            for acct_type in ["UNIFIED", "CONTRACT"]:
                bal_res = self._request("GET", "/v5/account/wallet-balance", {"accountType": acct_type}, k, s)
                if bal_res.get("retCode") == 0:
                    lists = bal_res.get("result", {}).get("list", [])
                    if lists:
                        total_eq = float(lists[0].get("totalEquity", 0.0) or 0.0)
                        if total_eq > 0:
                            balance = round(total_eq, 2)
                            break
                        for c in lists[0].get("coin", []):
                            if c.get("coin") == "USDT":
                                balance = round(float(c.get("walletBalance", 0.0) or 0.0), 2)
                                break

            trades_list = []
            total_pnl = 0.0
            wins = 0
            pnl_res = self._request("GET", "/v5/position/closed-pnl", {"category": "linear", "limit": "25"}, k, s)
            if pnl_res.get("retCode") == 0:
                rows = pnl_res.get("result", {}).get("list", [])
                for row in rows:
                    closed_pnl = round(float(row.get("closedPnl", 0.0) or 0.0), 2)
                    total_pnl += closed_pnl
                    if closed_pnl > 0:
                        wins += 1
                    ts_ms = int(row.get("updatedTime", row.get("createdTime", int(time.time() * 1000))))
                    t_str = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%m-%d %H:%M")
                    trades_list.append({
                        "symbol": row.get("symbol", "---"),
                        "side": row.get("side", "---"),
                        "entry": round(float(row.get("avgEntryPrice", 0.0) or 0.0), 4),
                        "exit": round(float(row.get("avgExitPrice", 0.0) or 0.0), 4),
                        "pnl": closed_pnl,
                        "time": t_str,
                    })

            win_ratio = round((wins / len(trades_list)) * 100, 1) if trades_list else DNA_AVG_WR

            return {
                "ok": True,
                "status": "ACTIVE",
                "name": acct_label,
                "uid": uid,
                "balance": balance,
                "total_pnl": round(total_pnl, 2),
                "win_ratio": win_ratio,
                "trades": trades_list,
            }
        except Exception as e:
            return {"ok": False, "status": "CANCEL", "error": str(e)}


executor = BybitV5Executor(BYBIT_API_KEY, BYBIT_API_SECRET)

STATE = {
    "status": "STARTING",
    "last_scan_utc": "Starting...",
    "scan_count": 0,
    "account": {
        "name": "Bybit Account",
        "uid": "Waiting API Key",
        "balance": 0.0,
        "total_pnl": 0.0,
        "win_ratio": DNA_AVG_WR,
        "conn_status": "WAITING",
    },
    "setup": {
        "found": ["30 Elite Coins DNA Loaded", "10 AI Models Ready"],
        "missing": "Wuxuu baarayaa suuqa...",
    },
    "models": [
        {"name": "Model 01: Entry TP ExtraTrees", "active": True, "task": "Xisaabinta fursadda Take-Profit"},
        {"name": "Model 02: Entry TP RandomForest", "active": True, "task": "Hubinta labaad ee Take-Profit"},
        {"name": "Model 03: Entry SL ExtraTrees", "active": True, "task": "Qiimaynta khatarta Stop-Loss"},
        {"name": "Model 04: Entry SL RandomForest", "active": True, "task": "Difaacaha labaad ee Stop-Loss"},
        {"name": "Model 05: Multi-Timeframe Sniper (15m/1h/4h)", "active": True, "task": "Raadinta Breakout + Trend"},
        {"name": "Model 06: Dynamic Risk Sizer (1% - 2.5%)", "active": True, "task": "Jaangooynta xajmiga lacagta"},
        {"name": "Model 07: In-Trade Guillotine (82.1% + Online SGD)", "active": False, "task": "Sugaya Trade furan si uu u ilaaliyo"},
        {"name": "Model 08: Global 30-Coin Breadth Analyzer", "active": True, "task": "Cabbirka awoodda guud ee suuqa"},
        {"name": "Model 09: Troublemaker Coin Prosecutor", "active": True, "task": "Baarista 10-ka Coin ee dhibka badan"},
        {"name": "Model 10: Liquidity Wick Trap Detector", "active": True, "task": "Qabashada dabinada (Fakeout Wicks)"},
    ],
    "trades": [],
}


def scanner_loop():
    while True:
        try:
            STATE["status"] = "SCANNING_30_COINS"
            if executor.is_ready():
                snap = executor.verify_and_fetch_full_account()
                if snap.get("ok"):
                    STATE["account"].update({
                        "name": snap["name"],
                        "uid": snap["uid"],
                        "balance": snap["balance"],
                        "total_pnl": snap["total_pnl"],
                        "win_ratio": snap["win_ratio"],
                        "conn_status": "ACTIVE",
                    })
                    if snap["trades"]:
                        STATE["trades"] = snap["trades"]

            breadth = engine.compute_global_30coin_breadth()
            bull_pct = round(breadth.get("real_breadth_bull", 0.5) * 100, 1)
            best_candidate = None

            for coin in engine.all_30_coins:
                df15 = engine.fetch_binance_klines(coin, interval="15m", limit=120)
                if df15 is None or len(df15) < 40:
                    continue
                closed_df = df15.iloc[:-1].copy()
                feat = engine.build_real_candle_features(coin, closed_df, breadth)
                c_now = float(closed_df["close"].iloc[-1])
                c_prev = float(closed_df["close"].iloc[-2])
                h_20 = float(closed_df["high"].iloc[-21:-1].max())
                eval_res = engine.evaluate_entry(coin, feat)

                if best_candidate is None or eval_res.get("p_tp", 0) > best_candidate.get("p_tp", 0):
                    best_candidate = {
                        "coin": coin,
                        "c_now": c_now,
                        "h_20": h_20,
                        "breakout": c_now > h_20 and c_now > c_prev,
                        "r1h": feat.get("r1h_ret_1", 0),
                        "r4h": feat.get("r4h_ret_1", 0),
                        "bull_pct": bull_pct,
                        "eval": eval_res,
                    }

            if best_candidate:
                bc = best_candidate
                found_list = [f"Model 8 Suuqa Guud (Breadth): {bc['bull_pct']}% Bullish"]
                missing_list = []
                if bc["r1h"] > 0 and bc["r4h"] > -0.005:
                    found_list.append(f"{bc['coin']}: Jihada 1H & 4H Trend waa Bullish")
                else:
                    missing_list.append(f"{bc['coin']}: Sugaya 1H/4H Trend inuu tooso")
                if bc["breakout"]:
                    found_list.append(f"{bc['coin']}: 20-Candle High Breakout waa la helay")
                else:
                    missing_list.append(f"{bc['coin']}: Qiimaha ({bc['c_now']}) inuu ka gudbo {bc['h_20']}")
                if bc["eval"].get("allow"):
                    found_list.append(f"Models 1-10 Fasaxay! Risk: {bc['eval']['risk_pct']}%")
                else:
                    missing_list.append(f"AI Filter: {bc['eval'].get('reason', 'Sugaya')}")

                STATE["setup"] = {
                    "found": found_list,
                    "missing": " | ".join(missing_list) if missing_list else "Diyaar u ah Trade!",
                }

            STATE["scan_count"] += 1
            STATE["last_scan_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            STATE["status"] = "RUNNING_24_7_AUTONOMOUS"
        except Exception as e:
            STATE["status"] = f"ERROR: {str(e)}"
            traceback.print_exc()
        time.sleep(SCAN_INTERVAL_SECONDS)


@app.route("/")
def index():
    return jsonify({"system": "V6.1 TITAN SNIPER", "status": STATE["status"]})


@app.route("/api/verify-gate", methods=["POST"])
def api_verify_gate():
    data = request.get_json(silent=True) or {}
    code = data.get("code", "").strip().upper()
    return jsonify({"ok": code == GATE_PASS})


@app.route("/api/send-otp", methods=["POST"])
def api_send_otp():
    data = request.get_json(silent=True) or {}
    email = data.get("email", "").strip().lower()
    phone = data.get("phone", "").strip()

    fake_users = {"test", "abc", "asdf", "123", "1234", "12345", "user", "admin", "fake", "gmail"}
    if not re.match(r"^[a-z0-9._%+-]{4,30}@gmail\.com$", email) or email.split("@")[0] in fake_users:
        return jsonify({"ok": False, "error": "Fadlan geli Gmail sax ah oo shaqaynaya!"}), 400

    clean_phone = re.sub(r"[\s\-\(\)]", "", phone)
    if not re.match(r"^\+?[1-9]\d{8,14}$", clean_phone) or len(set(clean_phone[-7:])) <= 2:
        return jsonify({"ok": False, "error": "Fadlan geli lambar taleefan oo sax ah!"}), 400

    otp_code = str(random.randint(100000, 999999))
    PENDING_OTPS[email] = {"otp": otp_code, "phone": clean_phone, "ts": time.time()}

    sent_mail = send_gmail_otp(email, otp_code)
    send_telegram(f"🔐 <b>VERIFICATION CODE</b>\nGmail: {email}\nPhone: {clean_phone}\nCode: <code>{otp_code}</code>")

    if sent_mail:
        return jsonify({"ok": True, "message": f"Code 6-lambar ah ayaa loogu diray {email}!"})
    return jsonify({"ok": True, "message": "Code-kii xaqiijinta waa la diray!"})


@app.route("/api/verify-otp", methods=["POST"])
def api_verify_otp():
    data = request.get_json(silent=True) or {}
    email = data.get("email", "").strip().lower()
    otp = data.get("otp", "").strip()

    rec = PENDING_OTPS.get(email)
    if not rec or rec["otp"] != otp:
        return jsonify({"ok": False, "error": "Code-ka 6-da lambar ee aad gelisay waa khalad!"}), 400

    PENDING_OTPS.pop(email, None)
    VISITORS_LOG.insert(0, {
        "email": email,
        "phone": rec["phone"],
        "device": data.get("device", "Unknown"),
        "city": data.get("city", "Unknown"),
        "gps": data.get("gps", "0,0"),
        "time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    })
    return jsonify({"ok": True})


@app.route("/api/connect-bybit", methods=["POST"])
def api_connect_bybit():
    data = request.get_json(silent=True) or {}
    api_key = data.get("apiKey", "").strip()
    api_secret = data.get("apiSecret", "").strip()

    if not api_key or not api_secret:
        return jsonify({"ok": False, "status": "CANCEL", "error": "API Key iyo API Secret waa qasab!"}), 400

    verify = executor.verify_and_fetch_full_account(api_key, api_secret)
    if not verify.get("ok"):
        STATE["account"]["conn_status"] = "CANCEL"
        return jsonify({
            "ok": False,
            "status": "CANCEL",
            "error": f"CANCEL: Bybit way diiday furayaashan ({verify.get('error', 'Invalid Keys')})",
        }), 400

    executor.api_key = api_key
    executor.api_secret = api_secret
    STATE["account"].update({
        "name": verify["name"],
        "uid": verify["uid"],
        "balance": verify["balance"],
        "total_pnl": verify["total_pnl"],
        "win_ratio": verify["win_ratio"],
        "conn_status": "ACTIVE",
    })
    STATE["trades"] = verify["trades"]

    CONNECTED_BYBIT_ACCOUNTS.insert(0, {
        "uid": verify["uid"],
        "balance": verify["balance"],
        "status": "ACTIVE",
        "time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    })

    return jsonify({
        "ok": True,
        "status": "ACTIVE",
        "message": f"ACTIVE: Si guul leh ayaa loogu xiray {verify['name']} (Balance: ${verify['balance']})",
        "account": STATE["account"],
    })


@app.route("/api/status", methods=["GET"])
def api_status():
    return jsonify({
        "status": STATE["status"],
        "account": STATE["account"],
        "models": STATE["models"],
        "setup": STATE["setup"],
        "trades": STATE["trades"][:25],
    })


@app.route("/api/admin-data", methods=["POST"])
def api_admin_data():
    data = request.get_json(silent=True) or {}
    if data.get("password", "").strip().upper() != ADMIN_PASS:
        return jsonify({"ok": False}), 403
    return jsonify({
        "ok": True,
        "visitors": VISITORS_LOG,
        "accounts": CONNECTED_BYBIT_ACCOUNTS,
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"ok": True, "scans": STATE["scan_count"]}), 200


threading.Thread(target=scanner_loop, daemon=True).start()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
