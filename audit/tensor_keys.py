"""Inventory named DGL v2 tensors, without interpreting anonymous columns as dates."""
import mmap,sys,struct
from pathlib import Path
for name in ['tfinance','tsocial']:
 path=Path(sys.argv[1])/name
 with path.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
  i=0
  while (i:=data.find(bytes.fromhex('3fa1b496f0405edd'),i))>=0:
   for n in range(1,min(257,i-7)):
    key=data[i-n:i]
    if data[i-n-8:i-n]==struct.pack('<Q',n) and key.isascii() and key.decode().isprintable():
     print(name,i,key.decode())
   i+=8
