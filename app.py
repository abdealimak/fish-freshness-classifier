import joblib, pandas as pd, streamlit as st

SAFE_ICE_TEMP_C = 4.0
st.set_page_config(page_title="Fish Freshness Grader", page_icon="🐟")

@st.cache_resource
def load():
    return joblib.load("fish_model.pkl")

art = load()
model, FEATURES = art["model"], art["features"]

st.title("🐟 Fish Freshness Grader")
st.caption(f"Model: {art['name']} · test accuracy {art['test_accuracy']:.0%}")

st.subheader("Sensory scores (1 = very poor, 5 = excellent)")
gill = st.slider("Gill colour (1 = brown/grey, 5 = bright red)", 1, 5, 4)
eye = st.slider("Eye clarity (1 = cloudy/sunken, 5 = clear/bulging)", 1, 5, 4)
odour = st.slider("Odour (1 = strong/sour, 5 = fresh sea smell)", 1, 5, 4)

st.subheader("Storage details")
c1, c2 = st.columns(2)
days = c1.number_input("Days since catch", min_value=0, max_value=30, value=1, step=1)
temp = c2.number_input("Ice temperature (°C)", min_value=-10.0, max_value=30.0, value=1.0, step=0.5)

if temp > SAFE_ICE_TEMP_C:
    st.warning(f"⚠️ Ice temperature {temp:.1f} °C is above the safe limit of {SAFE_ICE_TEMP_C:.0f} °C. "
               "Bacterial growth accelerates; check the cold chain.")

if st.button("Grade this fish", type="primary"):
    x = pd.DataFrame([[gill, eye, odour, days, temp]], columns=FEATURES)
    probs = dict(zip(model.classes_, model.predict_proba(x)[0]))
    grade = max(probs, key=probs.get)
    icon = {"Fresh": "🟢", "Acceptable": "🟡", "Spoiled": "🔴"}[grade]
    st.metric(f"{icon} Freshness grade", grade, f"{probs[grade]:.1%} probability", delta_color="off")
    st.bar_chart(pd.Series(probs, name="Probability").reindex(["Fresh", "Acceptable", "Spoiled"]))
    if grade == "Spoiled":
        st.error("Do not sell this stock.")

st.info("ℹ️ Sensory grading is subjective. This grade must be checked by a trained inspector before sale.")
