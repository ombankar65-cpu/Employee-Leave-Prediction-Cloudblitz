import os
import joblib
import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "knn.pkl"))

# Text choices use alphabetical label encoding. Check this matches your training code.
CHOICES = {
    "Education": ("Education", [(0, "Bachelors"), (1, "Masters"), (2, "PhD")]),
    "JoiningYear": ("Joining year", [(y, y) for y in range(2012, 2019)]),
    "City": ("City", [(0, "Bangalore"), (1, "New Delhi"), (2, "Pune")]),
    "PaymentTier": ("Payment tier", [(1, "Tier 1"), (2, "Tier 2"), (3, "Tier 3")]),
    "Age": ("Age", [(a, a) for a in range(22, 42)]),
    "Gender": ("Gender", [(0, "Female"), (1, "Male")]),
    "EverBenched": ("Ever benched", [(0, "No"), (1, "Yes")]),
    "ExperienceInCurrentDomain": ("Experience in domain (years)", [(n, n) for n in range(8)]),
}

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Employee Retention Predictor</title>
<link href="https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&display=swap" rel="stylesheet">
<style>
  * { box-sizing: border-box; margin: 0; }
  body {
    min-height: 100vh; display: grid; place-items: center; padding: 24px 16px;
    font-family: Sora, system-ui, sans-serif; color: #1d1b3a;
    background: linear-gradient(130deg, #1e1b4b, #4338ca, #0f766e, #1e1b4b);
    background-size: 300% 300%; animation: drift 16s ease infinite;
  }
  main {
    width: 100%; max-width: 640px; background: #fff; border-radius: 22px; overflow: hidden;
    box-shadow: 0 30px 70px rgba(10, 8, 40, .45); animation: rise .7s ease both;
  }
  header { background: #1e1b4b; color: #fff; text-align: center; padding: 30px 24px; }
  h1 { font-size: 1.6rem; }
  header p { color: #99f6e4; margin-top: 8px; font-size: .9rem; }
  form { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; padding: 30px; }
  label { display: grid; gap: 7px; font-size: .85rem; font-weight: 600; }
  select {
    width: 100%; padding: 12px; font: inherit; font-weight: 400; color: inherit;
    border: 2px solid #e0e1f5; border-radius: 10px; background: #f8f8ff; transition: .2s;
  }
  select:focus { outline: none; border-color: #4f46e5; box-shadow: 0 0 0 4px #4f46e52b; }
  button {
    grid-column: 1 / -1; padding: 15px; border: 0; border-radius: 12px; cursor: pointer;
    font: 700 1rem Sora, sans-serif; color: #fff; background: #f4511e; transition: .2s;
  }
  button:hover { transform: translateY(-2px); box-shadow: 0 10px 22px #f4511e66; }
  button:focus-visible { outline: 3px solid #1e1b4b; outline-offset: 3px; }
  .result {
    margin: 0 30px 30px; padding: 22px; border-radius: 14px; text-align: center;
    animation: pop .5s ease both;
  }
  .stay { background: #ecfdf5; color: #065f46; }
  .leave { background: #fff1f2; color: #9f1239; }
  .result h2 { font-size: 1.3rem; }
  .bar { height: 12px; margin: 14px 0 9px; border-radius: 9px; background: #0000001a; overflow: hidden; }
  .bar span { display: block; height: 100%; background: currentColor; animation: fill 1.1s ease both; }
  .error { background: #fff7ed; color: #9a3412; }
  @keyframes drift { 50% { background-position: 100% 50%; } }
  @keyframes rise { from { opacity: 0; transform: translateY(35px); } }
  @keyframes pop { from { opacity: 0; transform: scale(.85); } }
  @keyframes fill { from { width: 0; } }
  @media (max-width: 520px) { form { grid-template-columns: 1fr; padding: 22px; } }
  @media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
</style>
</head>
<body>
<main>
  <header>
    <h1>Employee Retention Predictor</h1>
    <p>Enter the employee's details to see if they are likely to leave.</p>
  </header>
  <form method="post" action="/#result">
    {% for key, (title, options) in choices.items() %}
    <label>{{ title }}
      <select name="{{ key }}" required>
        <option value="" disabled {{ 'selected' if not form.get(key) }}>Select</option>
        {% for value, text in options %}
        <option value="{{ value }}" {{ 'selected' if form.get(key) == value|string }}>{{ text }}</option>
        {% endfor %}
      </select>
    </label>
    {% endfor %}
    <button type="submit">Predict</button>
  </form>
  {% if error %}
  <div class="result error" id="result" role="alert">{{ error }}</div>
  {% elif result is not none %}
  <div class="result {{ 'leave' if result == 1 else 'stay' }}" id="result">
    <h2>{{ 'Likely to leave' if result == 1 else 'Likely to stay' }}</h2>
    <div class="bar"><span style="width: {{ chance }}%"></span></div>
    <p>Estimated chance of leaving: {{ chance }}%</p>
  </div>
  {% endif %}
</main>
</body>
</html>"""


@app.route("/", methods=["GET", "POST"])
def home():
    result = chance = error = None
    if request.method == "POST":
        try:
            row = {}
            for name in model.feature_names_in_:
                value = int(request.form[name])
                if value not in [v for v, _ in CHOICES[name][1]]:
                    raise ValueError(name)
                row[name] = value
            data = pd.DataFrame([row])
            result = int(model.predict(data)[0])
            chance = round(float(model.predict_proba(data)[0][1]) * 100)
        except (KeyError, ValueError):
            error = "Please choose a value for every field, then predict again."
    return render_template_string(PAGE, choices=CHOICES, form=request.form,
                                  result=result, chance=chance, error=error)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))