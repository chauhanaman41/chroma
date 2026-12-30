import hashlib
import importlib.metadata as md
import json
from pathlib import Path
import platform
import struct
import sys
import sysconfig
import zipfile

import chromadb
import chromadb_rust_bindings
import grpc
from grpc._cython import cygrpc
import numpy as np
import onnxruntime
import tokenizers

def verify(path):
    data = Path(path).read_bytes()
    pos = struct.unpack_from("<I", data, 60)[0]
    assert data[pos:pos+6] == b"PE\0\0\x64\xaa", path
    print("ARM64", path, flush=True)

print(platform.machine(), sys.version, sysconfig.get_platform(), flush=True)
assert sysconfig.get_platform() == 'win-arm64'
assert chromadb.__version__ == '1.5.9'
assert Path(chromadb.__file__).resolve().is_relative_to(sys.prefix)
for path in [sys.executable, sys._base_executable, cygrpc.__file__]:
    verify(path)
for name in ['chromadb','grpcio','onnxruntime','numpy','tokenizers','protobuf']:
    print(name, md.version(name))
for name in ['chromadb','grpcio']:
    dist = md.distribution(name)
    wheel, = Path("wheels").glob(name+"-*.whl")
    assert json.loads(dist.read_text("direct_url.json"))["archive_info"]["hashes"]["sha256"] == hashlib.sha256(wheel.read_bytes()).hexdigest()
    with zipfile.ZipFile(wheel) as z:
        assert z.testzip() is None
        native, = [p for p in z.namelist() if p.endswith('.pyd')]
        path = Path(dist.locate_file(native)).resolve()
        assert path.read_bytes() == z.read(native)
        assert path in [Path(m.__file__).resolve() for m in list(sys.modules.values()) if getattr(m,'__file__',None)], path
        verify(path)
mode=sys.argv[1]
if mode=='embedding':
    col=chromadb.EphemeralClient().create_collection("coffee_text")
    col.add(ids=["coffee","tea"],documents=["roasted coffee beans","green tea leaves"])
    assert col.query(query_texts=["roasted coffee beans"],n_results=1)["ids"] == [["coffee"]]
    print("Default embedding and text query passed")
else:
    client=chromadb.EphemeralClient() if mode=='memory' else chromadb.PersistentClient(path="db")
    data=np.random.default_rng(42).normal(size=(500,32)).astype('float32')
    if mode=='reopen':
        col=client.get_collection("native_test",embedding_function=None)
    else:
        col=client.create_collection("native_test",embedding_function=None)
        col.add(ids=[str(i) for i in range(500)],embeddings=data)
    assert col.count()==500
    for i in range(0,500,25):
        assert col.query(query_embeddings=data[i:i+1],n_results=1)['ids']==[[str(i)]],i
    col.update(ids=['0'],metadatas=[{'tested': True}])
    assert col.get(ids=['0'])['metadatas'][0]['tested']
    if mode!='write':
        col.delete(ids=['0'])
        assert col.count()==499
    print(mode, "500 vectors, 20 searches, metadata and count passed")
