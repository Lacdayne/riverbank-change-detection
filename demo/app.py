"""Optional Streamlit front end for prepared V3 test patches (research only)."""
import os
from pathlib import Path
import streamlit as st
from inference import load_context,predict,color_mask,DEFAULT_DATA,DEFAULT_OPENCD,ROOT

st.set_page_config(page_title='RiverBank AI',layout='wide')
st.title('RiverBank AI | Sentinel-2 change detection')
st.caption('Research demonstration · Five-band image pairs · Pseudo-label evaluation · Not an early warning system')
data=Path(os.environ.get('DATA_ROOT',str(DEFAULT_DATA))); opencd=Path(os.environ.get('OPENCD_DIR',str(DEFAULT_OPENCD))); archives=Path(os.environ.get('ARCHIVE_DIR',str(ROOT/'05_RELEASES')))
@st.cache_resource
def context(data,opencd,archives):
    return load_context(data,opencd,archives,'snunet')
try:
    ctx=context(data,opencd,archives)
except Exception as exc:
    st.error('Model or prepared dataset unavailable. Follow demo/README.md. '+str(exc));st.stop()
patch=st.selectbox('Select a prepared held-out test patch',ctx[2]); index=ctx[2].index(patch)
if st.button('Run model',type='primary'):
    try: st.session_state['preview']=predict(ctx,index)
    except Exception as exc: st.error(str(exc));st.stop()
r=st.session_state.get('preview')
if r and r['patch_id']==patch:
    for col,img,label in zip(st.columns(5),[r['a'],r['b'],color_mask(r['label']),color_mask(r['pred']),r['overlay']],['Time A (NIR/R/G)','Time B (NIR/R/G)','Pseudo-label','Model prediction','Overlay']):
        col.image(img,caption=label,use_container_width=True)
    st.write('Red = erosion · Blue = deposition · Gray = stable · White = ignored')
    import io,numpy as np
    b=io.BytesIO();np.save(b,r['pred']);st.download_button('Download predicted mask (.npy)',b.getvalue(),file_name=patch+'_mask.npy')
st.info('Only canonical prepared 256×256 five-band patches are supported; labels are used for the display/evaluation mask, not as image inputs.')
