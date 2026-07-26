import numpy as np
from dataclasses import dataclass
from paddleocr import PaddleOCR

_ocr=PaddleOCR(use_doc_orientation_classify=False,use_doc_unwarping=False,use_textline_orientation=False,lang='ch')

MIN_SUBTITLE_SEC=0.3
Y_SEARCH_RATIO=0.5
Y_PAD=10
CONF_THRESH=0.6
MIN_TEXT_LEN=2
BOUNDARY_PAD_FRAMES=2 # mask a bit earlier than the detected boundary, to avoid flash-before-mask

@dataclass
class Mask:
    top:int; bottom:int; left:int; right:int
    @property
    def top_y(self): return self.top
    @staticmethod
    def everything_below(y,h,w): return Mask(max(0,y),h,0,w)

class Frame:
    __slots__=('data',)
    def __init__(self,data): self.data=data
    @property
    def shape(self): return self.data.shape
    def __getitem__(self,m): return self.data[m.top:m.bottom,m.left:m.right]
    def __setitem__(self,m,v): self.data[m.top:m.bottom,m.left:m.right]=v
    def copy(self): return Frame(self.data.copy())

@dataclass
class Subtitle:
    start:int; text:str; mask:Mask; masked:np.ndarray; end:int=None

@dataclass
class SubtitleImage:
    start:int; end:int; image:np.ndarray

def is_very_different_from(a,b,pixel_thresh=30,frac_thresh=0.15):
    if a.shape!=b.shape: return True
    diff=np.abs(a.astype(int)-b.astype(int)).sum(axis=-1)
    return (diff>pixel_thresh).mean()>frac_thresh

def find_subtitle_text_in_frame(frame,conf_thresh=CONF_THRESH,region=None,y_pad=Y_PAD):
    h,w=frame.shape[:2]
    if region is not None:
        y0=max(0,region.top-y_pad); y1=min(h,region.bottom+y_pad)
        x0=max(0,region.left); x1=min(w,region.right)
        crop=frame.data[y0:y1,x0:x1]; off_y,off_x=y0,x0
    else:
        y0=int(h*Y_SEARCH_RATIO)
        crop=frame.data[y0:]; off_y,off_x=y0,0
    results=list(_ocr.predict(crop))
    if not results: return None,None
    res=results[0]
    texts,scores,boxes=res['rec_texts'],res['rec_scores'],res['rec_boxes']
    keep=[i for i,s in enumerate(scores) if s>=conf_thresh]
    if not keep: return None,None
    kb=np.array([boxes[i] for i in keep])
    x0b,ymin=kb[:,0].min(),kb[:,1].min(); x1b,ymax=kb[:,2].max(),kb[:,3].max()
    mask=Mask(int(ymin)+off_y,int(ymax)+off_y+1,int(x0b)+off_x,int(x1b)+off_x+1)
    return ' '.join(texts[i] for i in keep),mask

def text_changed(frame,current):
    if current is not None:
        if not is_very_different_from(frame[current.mask],current.masked):
            return False,current.text,current.mask
        region_text,_=find_subtitle_text_in_frame(frame,region=current.mask)
        if region_text==current.text:
            return False,current.text,current.mask # pixels shifted but text is unchanged
    # genuine change (or nothing tracked yet) — search the WHOLE frame, not the stale region
    text,mask=find_subtitle_text_in_frame(frame)
    cur_text=current.text if current is not None else None
    return text!=cur_text,text,mask

def find_boundary(frames,lo,hi,ref_text,region=None):
    # binary search: frames[lo] matches ref_text, frames[hi] doesn't. find first index in (lo,hi] that differs.
    # assumes a single monotonic transition in this range — see caveats in conversation history.
    while hi-lo>1:
        mid=(lo+hi)//2
        text,_=find_subtitle_text_in_frame(frames[mid],region=region)
        if text==ref_text: lo=mid
        else: hi=mid
    return hi

def passes_filter(sub,min_duration_frames):
    return (sub.end-sub.start)>=min_duration_frames and len(sub.text.strip())>=MIN_TEXT_LEN
