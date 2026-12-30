import subprocess, sys, time, urllib.request
from pathlib import Path
import chromadb

server = subprocess.Popen([str(Path(sys.executable).with_name("chroma.exe")), "run", "--path", "http-db", "--host", "127.0.0.1", "--port", "8089"])
try:
    for _ in range(60):
        if server.poll() is not None:
            raise RuntimeError("Server exited early")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8089/api/v2/heartbeat",timeout=2) as resp:
                if resp.status == 200:
                    break
        except OSError:
            time.sleep(1)
    else:
        raise TimeoutError("Chroma server did not start")
    client = chromadb.HttpClient(host="127.0.0.1",port=8089)
    assert client.heartbeat() > 0
    col = client.create_collection("native_http",embedding_function=None)
    col.add(ids=["a","b"],embeddings=[[1.,0.],[0.,1.]])
    assert col.query(query_embeddings=[[1.,0.]],n_results=1)["ids"]==[["a"]]
    client.delete_collection("native_http")
    print("HTTP server heartbeat, insert, query and delete passed")
finally:
    if server.poll() is None:
        subprocess.run(["taskkill","/PID",str(server.pid),"/T","/F"],check=True)
        server.wait(timeout=15)
