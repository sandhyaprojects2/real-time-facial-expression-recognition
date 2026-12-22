import av
import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode

from src.camera import analyze, make_detector
from src.predict import load_ensemble

st.set_page_config(page_title='Expression Detector', layout='wide')
st.title('Live Facial Expression Detector')
st.caption('Classifies visible expressions, not internal emotions. Use with consent.')
version = st.selectbox('Ensemble', ['three', 'two'], format_func=lambda x: f'{x.title()}-model ensemble')


@st.cache_resource
def get_model(version):
    return load_ensemble(version)


try:
    model = get_model(version)
except FileNotFoundError as error:
    st.warning(str(error))
    st.stop()

detector = make_detector()


def process(frame):
    image, _ = analyze(
        frame.to_ndarray(format='bgr24'), model, detector,
        show_quit_hint=False
    )
    return av.VideoFrame.from_ndarray(image, format='bgr24')


webrtc_streamer(
    key=f'expression-camera-{version}',
    mode=WebRtcMode.SENDRECV,
    video_frame_callback=process,
    media_stream_constraints={'video': True, 'audio': False},
    async_processing=False,
)
