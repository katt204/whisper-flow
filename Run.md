##server
uvicorn whisperflow.fast_server:app --host 0.0.0.0 --port 8181

##client
python .examples\ws_client_gui.py