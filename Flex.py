from sklearn.ensemble import RandomForestRegressor
import pandas as pd
import numpy as np
import streamlit as st
import re
import itertools

st.title('Composite Fiber Stack — Flexural Strength & Deflection Predictor')

# Load the flexural dataset
@st.cache_data
def load_flexural_data():
    df = pd.DataFrame({
        'Type': ['GGGGGG','KKKKKK','CCCCC','[K/G/C/C/G/K]','[C/G/K/K/G/C]','[G/C/K/K/C/G]'],
        'Area_mm2':[44.45,45.72,46.99,45.59,46.86,46.10],
        'Fmax_N':[4980,7140,7080,6420,7620,6540],
        'Flexural_MPa':[112.04,156.17,150.67,140.81,162.60,141.86],
        'Deflection_mm':[11.25,21.22,14.22,18.40,16.29,15.88]
    })

    def extract_stack(type_str):
        items = re.findall(r'[CKG]', str(type_str))
        if len(items) == 0:  # Non-hybrid single type (e.g. G6, K6)
            items = [re.findall(r'[CKG]', type_str)[0]] * 6
        return items if len(items) == 6 else []

    def to_int(f):
        return {'G': 0, 'C': 1, 'K': 2}[f]

    stacks = df['Type'].apply(extract_stack)
    valid_rows = stacks.apply(len) == 6
    df = df[valid_rows].reset_index(drop=True)
    stacks = stacks[valid_rows].reset_index(drop=True)

    for i in range(6):
        df[f'f{i+1}'] = stacks.apply(lambda x: to_int(x[i]))

    X = df[[f'f{i+1}' for i in range(6)] + ['Area_mm2']]
    y1 = df['Flexural_MPa']
    y2 = df['Deflection_mm']
    return df, X, y1, y2

df, X, y1, y2 = load_flexural_data()

# Train models for Flexural and Deflection
@st.cache_resource
def train_models(X, y1, y2):
    model_flex = RandomForestRegressor(n_estimators=200, random_state=42)
    model_defl = RandomForestRegressor(n_estimators=200, random_state=42)
    model_flex.fit(X, y1)
    model_defl.fit(X, y2)
    return model_flex, model_defl

model_flex, model_defl = train_models(X, y1, y2)

# User stack selection
st.write('Select a 6-layer fiber stack:')
fiber_names = ['G', 'C', 'K']
fiber_ints = {'G': 0, 'C': 1, 'K': 2}
cols = st.columns(6)
selected = []
for i in range(6):
    sel = cols[i].selectbox(f'Layer {i+1}', fiber_names, index=0)
    selected.append(fiber_ints[sel])

# User input for Area
Area_input = st.number_input('Cross-sectional Area (mm²)', min_value=10.0, max_value=200.0, value=46.0)

# Predict single configuration
if st.button('Predict Flexural Strength & Deflection'):
    X_input = np.array(selected + [Area_input]).reshape(1, -1)
    Flexural_pred = model_flex.predict(X_input)[0]
    Deflection_pred = model_defl.predict(X_input)[0]

    st.subheader('Predicted Properties:')
    st.write(f"**Flexural Strength (σₘₐₓ)**: {Flexural_pred:.2f} MPa")
    st.write(f"**Deflection (δ)**: {Deflection_pred:.2f} mm")

# Generate all possible combinations
if st.button('Generate All Combinations'):
    all_combos = list(itertools.product(fiber_names, repeat=6))
    combo_data = []

    for combo in all_combos:
        encoded = [fiber_ints[f] for f in combo]
        X_input = np.array(encoded + [Area_input]).reshape(1, -1)
        Flexural_pred = model_flex.predict(X_input)[0]
        Deflection_pred = model_defl.predict(X_input)[0]
        combo_str = "/".join(combo)
        combo_data.append({
            "Type": combo_str,
            "Area_mm2": Area_input,
            "Pred_Flexural_MPa": Flexural_pred,
            "Pred_Deflection_mm": Deflection_pred
        })
    
    result_df = pd.DataFrame(combo_data).sort_values(by='Pred_Flexural_MPa', ascending=False)
    st.subheader(f"All Possible Combinations ({len(result_df)} Total)")
    st.dataframe(result_df.head(20))  # Show first 20 for readability

    # Download link
    csv = result_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download All Predictions as CSV",
        data=csv,
        file_name="all_combinations_flexural_predictions.csv",
        mime="text/csv"
    )
