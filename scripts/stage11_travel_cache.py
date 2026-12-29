"""Bounded exact-byte memoization of the pure NumPy travel-time kernel."""
from collections import OrderedDict
import numpy as np


def memoized(original, maximum_bytes=8*1024*1024):
    cache=OrderedDict();used=0;counts={'hits':0,'misses':0}
    def travel(distance,v0,a,vmax):
        nonlocal used
        if distance<=0:return original(distance,v0,a,vmax)
        key=(distance,v0.dtype.str,v0.shape,v0.tobytes(),a,vmax)
        if key in cache:
            counts['hits']+=1;value=cache.pop(key);cache[key]=value
            return value.copy()
        counts['misses']+=1;value=original(distance,v0,a,vmax)
        size=len(key[3])+value.nbytes+256
        if size<=maximum_bytes:
            while cache and used+size>maximum_bytes:
                old,entry=cache.popitem(last=False);used-=len(old[3])+entry.nbytes+256
            cache[key]=value.copy();used+=size
        return value
    travel.counts=counts
    travel.cached_bytes=lambda:used
    return travel


def install():
    from src.control import conflict_gap_controller as module
    if hasattr(module._travel_time_array,'cached_bytes'):return module._travel_time_array
    module._travel_time_array=memoized(module._travel_time_array)
    return module._travel_time_array
