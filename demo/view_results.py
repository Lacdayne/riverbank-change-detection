"""Static portfolio viewer for already recorded figures; no live model inference."""
from pathlib import Path
import streamlit as st
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
st.set_page_config(page_title="RiverBank AI | Research results",layout="wide")
st.title("RiverBank AI")
st.caption("Recorded research results · retrospective change detection · no live inference")
st.markdown("Six deep learning architectures for Sentinel-2 directional change detection.")
st.write("The historical V3 benchmark was evaluated against pseudo-labels. The available original raster rebuild differs from the historical canonical patch set.")
df=pd.read_csv(ROOT/'results/tables/benchmark_overall.csv')
st.dataframe(df[['Model','F1_change','F1_erosion','F1_deposition','Score_selection']],hide_index=True)
st.image(str(ROOT/'results/v3/Figure_4_5_deep_learning_benchmark.png'),caption="Historical V3 benchmark")
st.subheader("Refined dataset experiment — saved prediction examples")
st.image(str(ROOT/'results/refined/Figure_4_10_snunet_refined_qualitative_predictions.png'),caption="Research report Figure 4.10 — SNUNet Refined epoch 84. Not live predictions or V3 examples.")
st.info("The complete source and data audit are in the repository. Live inference is a separate optional application.")
