"""
House Price Prediction — Step 2: Deploy (Flask API)
====================================================
Run: python house_app.py
Open: http://localhost:5000
"""

from flask import Flask, request, jsonify
import pickle
import numpy as np
import os
import subprocess
import sys

app = Flask(__name__)

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(BASE_DIR, 'house_model.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'house_scaler.pkl')

# Train if pkl files missing (first deploy on Render)
if not os.path.exists(MODEL_PATH):
    print("Model not found — training now...")
    subprocess.run([sys.executable, os.path.join(BASE_DIR, 'house_build.py')], check=True)

with open(MODEL_PATH,  'rb') as f: model  = pickle.load(f)
with open(SCALER_PATH, 'rb') as f: scaler = pickle.load(f)
print("Model loaded!")

FEATURE_NAMES = [
    'MedInc', 'HouseAge', 'AveRooms', 'AveBedrms',
    'Population', 'AveOccup', 'Latitude', 'Longitude',
    'RoomsPerPerson', 'BedroomRatio'
]

def predict_price(data):
    med_inc    = float(data['med_inc'])
    house_age  = float(data['house_age'])
    ave_rooms  = float(data['ave_rooms'])
    ave_bedrms = float(data['ave_bedrms'])
    population = float(data['population'])
    ave_occup  = float(data['ave_occup'])
    latitude   = float(data['latitude'])
    longitude  = float(data['longitude'])

    rooms_per_person = ave_rooms / max(ave_occup, 0.1)
    bedroom_ratio    = ave_bedrms / max(ave_rooms, 0.1)

    features = np.array([[
        med_inc, house_age, ave_rooms, ave_bedrms,
        population, ave_occup, latitude, longitude,
        rooms_per_person, bedroom_ratio
    ]])
    scaled = scaler.transform(features)
    price  = model.predict(scaled)[0]
    return max(0, round(price * 100_000, 0))


@app.route('/')
def home():
    return HTML, 200, {'Content-Type': 'text/html'}


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data:
        return jsonify({'error': 'No data provided'}), 400
    try:
        price = predict_price(data)
        # Price range estimate (+/- 15%)
        low  = round(price * 0.85, 0)
        high = round(price * 1.15, 0)
        return jsonify({
            'price':      int(price),
            'range_low':  int(low),
            'range_high': int(high),
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/health')
def health():
    return jsonify({'status': 'ok'})


HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>House Price Predictor</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;background:#f5f5f0;min-height:100vh;padding:2rem;color:#1a1a1a}
.wrap{max-width:680px;margin:0 auto}
h1{font-size:24px;font-weight:600;margin-bottom:4px}
.sub{font-size:14px;color:#666;margin-bottom:2rem}
.card{background:#fff;border:1px solid #e5e5e0;border-radius:14px;padding:1.5rem;margin-bottom:1rem}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:1rem}
@media(max-width:480px){.grid{grid-template-columns:1fr}}
label{font-size:12px;color:#666;display:block;margin-bottom:5px;text-transform:uppercase;letter-spacing:.04em}
input{width:100%;padding:10px 12px;border:1px solid #ddd;border-radius:8px;font-size:14px;color:#1a1a1a;outline:none;background:#fafaf8}
input:focus{border-color:#2563eb}
.hint{font-size:11px;color:#999;margin-top:3px}
.btn{width:100%;padding:13px;background:#2563eb;color:#fff;border:none;border-radius:10px;font-size:15px;font-weight:500;cursor:pointer;margin-top:.5rem;transition:background .2s}
.btn:hover{background:#1d4ed8}
.btn:disabled{background:#aaa;cursor:not-allowed}
.result{margin-top:1.5rem;border-radius:12px;padding:1.5rem;background:#f0f7ff;border:1px solid #bfdbfe;display:none;text-align:center}
.price-label{font-size:13px;color:#3b82f6;margin-bottom:6px}
.price{font-size:36px;font-weight:700;color:#1e40af;margin-bottom:8px}
.range{font-size:13px;color:#64748b}
.breakdown{margin-top:1rem;text-align:left;border-top:1px solid #bfdbfe;padding-top:1rem}
.breakdown-title{font-size:12px;color:#64748b;margin-bottom:8px;text-transform:uppercase;letter-spacing:.04em}
.bar-row{display:flex;align-items:center;gap:8px;margin-bottom:6px}
.bar-label{font-size:12px;color:#475569;width:110px;flex-shrink:0}
.bar-track{flex:1;height:6px;background:#dbeafe;border-radius:99px;overflow:hidden}
.bar-fill{height:100%;background:#3b82f6;border-radius:99px;transition:width .6s ease}
.bar-val{font-size:12px;color:#64748b;width:50px;text-align:right;flex-shrink:0}
.loading{text-align:center;color:#666;font-size:14px;padding:1rem;display:none}
.error{color:#dc2626;font-size:13px;padding:.75rem 1rem;background:#fef2f2;border:1px solid #fecaca;border-radius:8px;margin-top:1rem;display:none}
.presets{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:1.2rem}
.preset{font-size:12px;padding:5px 12px;border:1px solid #ddd;border-radius:20px;background:#fafaf8;cursor:pointer;color:#555;transition:all .15s}
.preset:hover{background:#eff6ff;border-color:#93c5fd;color:#1d4ed8}
</style>
</head>
<body>
<div class="wrap">
  <h1>House Price Predictor</h1>
  <p class="sub">Linear Regression · California Housing Dataset · Trained on 16,000+ homes</p>

  <div class="card">
    <p style="font-size:13px;color:#666;margin-bottom:12px">Load a preset or enter values manually:</p>
    <div class="presets">
      <button class="preset" onclick="loadPreset('budget')">Budget home</button>
      <button class="preset" onclick="loadPreset('average')">Average home</button>
      <button class="preset" onclick="loadPreset('luxury')">Luxury home</button>
      <button class="preset" onclick="loadPreset('sf')">San Francisco</button>
    </div>

    <div class="grid">
      <div>
        <label>Median income (×$10K)</label>
        <input type="number" id="med_inc" value="5.0" step="0.1" min="0.5" max="15"/>
        <div class="hint">e.g. 5.0 = $50,000/yr</div>
      </div>
      <div>
        <label>House age (years)</label>
        <input type="number" id="house_age" value="20" step="1" min="1" max="52"/>
      </div>
      <div>
        <label>Avg rooms per house</label>
        <input type="number" id="ave_rooms" value="5.0" step="0.1" min="1"/>
      </div>
      <div>
        <label>Avg bedrooms per house</label>
        <input type="number" id="ave_bedrms" value="1.0" step="0.1" min="0.5"/>
      </div>
      <div>
        <label>Block population</label>
        <input type="number" id="population" value="1000" step="50" min="10"/>
      </div>
      <div>
        <label>Avg occupants per house</label>
        <input type="number" id="ave_occup" value="3.0" step="0.1" min="1"/>
      </div>
      <div>
        <label>Latitude</label>
        <input type="number" id="latitude" value="34.0" step="0.1"/>
        <div class="hint">LA ≈ 34, SF ≈ 37.7</div>
      </div>
      <div>
        <label>Longitude</label>
        <input type="number" id="longitude" value="-118.0" step="0.1"/>
        <div class="hint">CA range: -114 to -124</div>
      </div>
    </div>

    <button class="btn" onclick="predictPrice()">Predict price</button>
    <div class="loading" id="loading">Calculating...</div>
    <div class="error" id="error"></div>

    <div class="result" id="result">
      <div class="price-label">Estimated home value</div>
      <div class="price" id="price-display"></div>
      <div class="range" id="range-display"></div>
      <div class="breakdown">
        <div class="breakdown-title">Key factors driving this price</div>
        <div id="factors"></div>
      </div>
    </div>
  </div>
</div>

<script>
const presets = {
  budget:  {med_inc:2.5, house_age:40, ave_rooms:3.5, ave_bedrms:1.0, population:1200, ave_occup:3.5, latitude:36.5, longitude:-119.5},
  average: {med_inc:5.0, house_age:20, ave_rooms:5.0, ave_bedrms:1.0, population:1000, ave_occup:3.0, latitude:34.0, longitude:-118.0},
  luxury:  {med_inc:12.0, house_age:10, ave_rooms:8.0, ave_bedrms:1.5, population:500, ave_occup:2.5, latitude:37.4, longitude:-122.1},
  sf:      {med_inc:9.0, house_age:35, ave_rooms:4.5, ave_bedrms:1.0, population:800, ave_occup:2.8, latitude:37.77, longitude:-122.4},
};

function loadPreset(key) {
  const p = presets[key];
  Object.keys(p).forEach(k => document.getElementById(k).value = p[k]);
  document.getElementById('result').style.display = 'none';
  document.getElementById('error').style.display  = 'none';
}

async function predictPrice() {
  const fields = ['med_inc','house_age','ave_rooms','ave_bedrms','population','ave_occup','latitude','longitude'];
  const data = {};
  for (const f of fields) {
    const v = parseFloat(document.getElementById(f).value);
    if (isNaN(v)) { showError('Please fill in all fields.'); return; }
    data[f] = v;
  }

  document.getElementById('loading').style.display = 'block';
  document.getElementById('result').style.display  = 'none';
  document.getElementById('error').style.display   = 'none';
  document.querySelector('.btn').disabled = true;

  try {
    const r = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify(data)
    });
    const d = await r.json();
    if (!r.ok) { showError(d.error); return; }
    showResult(d, data);
  } catch(e) {
    showError('Could not connect to server.');
  } finally {
    document.getElementById('loading').style.display = 'none';
    document.querySelector('.btn').disabled = false;
  }
}

function showResult(d, inputs) {
  document.getElementById('price-display').textContent = '$' + d.price.toLocaleString();
  document.getElementById('range-display').textContent =
    'Estimated range: $' + d.range_low.toLocaleString() + ' — $' + d.range_high.toLocaleString();

  const factors = [
    {label:'Income level',   val: Math.min(inputs.med_inc / 15, 1)},
    {label:'Avg rooms',      val: Math.min((inputs.ave_rooms - 1) / 10, 1)},
    {label:'House age',      val: 1 - Math.min(inputs.house_age / 52, 1)},
    {label:'Occupancy',      val: 1 - Math.min((inputs.ave_occup - 1) / 6, 1)},
  ];

  document.getElementById('factors').innerHTML = factors.map(f => `
    <div class="bar-row">
      <span class="bar-label">${f.label}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.round(f.val*100)}%"></div></div>
      <span class="bar-val">${Math.round(f.val*100)}%</span>
    </div>`).join('');

  document.getElementById('result').style.display = 'block';
}

function showError(msg) {
  const el = document.getElementById('error');
  el.textContent = msg;
  el.style.display = 'block';
}
</script>
</body>
</html>"""


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"Starting House Price Predictor at http://localhost:{port}")
    app.run(host='0.0.0.0', port=port, debug=False)
