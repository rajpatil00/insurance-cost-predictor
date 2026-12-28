import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

with open(Path(__file__).parent / "xgboost.pkl", "rb") as f:
    model = pickle.load(f)

# Encodings the model expects
GENDERS = {"female": 0, "male": 1}
SMOKER = {"no": 0, "yes": 1}
REGIONS = {"northeast": 0, "northwest": 1, "southeast": 2, "southwest": 3}

# Allowed (min, max), matching the range of the training data
LIMITS = {"age": (18, 64), "bmi": (15.0, 55.0), "children": (0, 5)}

DEFAULTS = {"age": "30", "gender": "female", "bmi": "25.0",
            "children": "0", "smoker": "no", "region": "northeast"}


def read_number(form, name, cast):
    low, high = LIMITS[name]
    label = "BMI" if name == "bmi" else name.title()
    try:
        value = cast(form.get(name, ""))
    except ValueError:
        raise ValueError(f"{label} must be a number.")
    if not low <= value <= high:
        raise ValueError(f"{label} must be between {low:g} and {high:g}.")
    return value


def read_choice(form, name, choices):
    value = form.get(name, "")
    if value not in choices:
        raise ValueError(f"Please choose a valid {name}.")
    return choices[value]


@app.route("/", methods=["GET", "POST"])
def home():
    values, result, error = DEFAULTS.copy(), None, None

    if request.method == "POST":
        values.update(request.form.to_dict())
        try:
            row = pd.DataFrame([{
                "age": read_number(request.form, "age", int),
                "gender": read_choice(request.form, "gender", GENDERS),
                "bmi": read_number(request.form, "bmi", float),
                "children": read_number(request.form, "children", int),
                "smoker": read_choice(request.form, "smoker", SMOKER),
                "region": read_choice(request.form, "region", REGIONS),
            }])
            prediction = max(float(model.predict(row)[0]), 0.0)
            result = f"{prediction:,.2f}"
        except ValueError as exc:
            error = str(exc)

    return render_template_string(PAGE, v=values, result=result, error=error,
                                  regions=REGIONS, limits=LIMITS)


@app.route("/health")
def health():
    return {"status": "ok"}


PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Insurance Cost Predictor</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    background: linear-gradient(135deg, #0f2a43, #13756f);
    min-height: 100vh; display: grid; place-items: center;
    padding: 24px 16px; color: #16283a;
  }
  .card {
    width: 100%; max-width: 920px; background: #fff; border-radius: 20px;
    overflow: hidden; display: grid; grid-template-columns: 1.4fr 1fr;
    box-shadow: 0 24px 60px rgba(0,0,0,.3);
  }
  .form-side { padding: 36px; }
  h1 { font-size: 1.7rem; margin-bottom: 6px; }
  .sub { color: #5c6b7a; margin-bottom: 26px; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
  label, legend { display: block; font-size: .85rem; font-weight: 600; margin-bottom: 6px; }
  fieldset { border: 0; }
  input[type=number], select {
    width: 100%; padding: 12px; font: inherit; border: 1.5px solid #d5dde5;
    border-radius: 10px; background: #f8fafb;
  }
  .toggle { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .toggle label { margin: 0; cursor: pointer; }
  .toggle input { position: absolute; opacity: 0; }
  .toggle span {
    display: block; text-align: center; padding: 11px; border-radius: 10px;
    border: 1.5px solid #d5dde5; background: #f8fafb; font-size: .95rem;
  }
  .toggle input:checked + span { background: #13756f; border-color: #13756f; color: #fff; }
  .toggle input:focus-visible + span { outline: 3px solid #f2a541; }
  input:focus, select:focus { outline: 2px solid #13756f; }
  button {
    width: 100%; margin-top: 26px; padding: 14px; border: 0; border-radius: 12px;
    background: #f2a541; color: #16283a; font-size: 1rem; font-weight: 700;
    font-family: inherit; cursor: pointer;
  }
  button:hover { filter: brightness(1.07); }
  .result-side {
    background: #0f2a43; color: #fff; padding: 36px; text-align: center;
    display: flex; flex-direction: column; justify-content: center; gap: 14px;
  }
  .label { text-transform: uppercase; letter-spacing: .1em; font-size: .75rem; color: #9fc9c5; }
  .amount { font-size: 2.5rem; font-weight: 800; overflow-wrap: anywhere; }
  .muted { color: #b7c5d3; font-size: .9rem; line-height: 1.5; }
  .error { background: #fdecea; color: #a12622; padding: 12px; border-radius: 10px; margin-bottom: 18px; }
  @media (max-width: 720px) {
    .card { grid-template-columns: 1fr; }
    .form-side, .result-side { padding: 26px; }
  }
  @media (max-width: 440px) { .grid { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<main class="card">
  <section class="form-side">
    <h1>Insurance Cost Predictor</h1>
    <p class="sub">Enter your details to estimate annual medical charges.</p>
    {% if error %}<div class="error" role="alert">{{ error }}</div>{% endif %}
    <form method="post">
      <div class="grid">
        <div>
          <label for="age">Age</label>
          <input id="age" name="age" type="number" required
                 min="{{ limits.age[0] }}" max="{{ limits.age[1] }}" value="{{ v.age }}">
        </div>
        <fieldset>
          <legend>Gender</legend>
          <div class="toggle">
            {% for g in ['female', 'male'] %}
            <label><input type="radio" name="gender" value="{{ g }}"
              {% if v.gender == g %}checked{% endif %}><span>{{ g|title }}</span></label>
            {% endfor %}
          </div>
        </fieldset>
        <div>
          <label for="bmi">BMI</label>
          <input id="bmi" name="bmi" type="number" step="0.01" required
                 min="{{ limits.bmi[0] }}" max="{{ limits.bmi[1] }}" value="{{ v.bmi }}">
        </div>
        <div>
          <label for="children">Children</label>
          <input id="children" name="children" type="number" required
                 min="{{ limits.children[0] }}" max="{{ limits.children[1] }}" value="{{ v.children }}">
        </div>
        <fieldset>
          <legend>Smoker</legend>
          <div class="toggle">
            {% for s in ['no', 'yes'] %}
            <label><input type="radio" name="smoker" value="{{ s }}"
              {% if v.smoker == s %}checked{% endif %}><span>{{ s|title }}</span></label>
            {% endfor %}
          </div>
        </fieldset>
        <div>
          <label for="region">Region</label>
          <select id="region" name="region">
            {% for r in regions %}
            <option value="{{ r }}" {% if v.region == r %}selected{% endif %}>{{ r|title }}</option>
            {% endfor %}
          </select>
        </div>
      </div>
      <button type="submit">Predict cost</button>
    </form>
  </section>
  <aside class="result-side" aria-live="polite">
    <div class="label">Estimated annual charges</div>
    {% if result %}
      <div class="amount">${{ result }}</div>
      <p class="muted">Based on the details you entered.</p>
    {% else %}
      <div class="amount">$ &mdash;</div>
      <p class="muted">Fill in the form and select Predict cost.</p>
    {% endif %}
    <p class="muted">This is a machine learning estimate, not an insurance quote.</p>
  </aside>
</main>
</body>
</html>
"""


if __name__ == "__main__":
    app.run(debug=False)
