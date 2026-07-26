import sys,os,subprocess,cv2
from tqdm import tqdm
from subtitles import Frame,Mask,Subtitle,SubtitleImage,text_changed,find_boundary,passes_filter,find_subtitle_text_in_frame,MIN_SUBTITLE_SEC,BOUNDARY_PAD_FRAMES

def write_srt(subtitles,fps,path):
    def fmt(i):
        t=i/fps; h,m,s=int(t//3600),int(t%3600//60),t%60
        return f"{h:02d}:{m:02d}:{s:06.3f}".replace('.',',')
    with open(path,'w',encoding='utf-8') as f:
        for n,sub in enumerate(subtitles,1):
            f.write(f"{n}\n{fmt(sub.start)} --> {fmt(sub.end)}\n{sub.text}\n\n")

def remove_from_frame(frame,mask):
    out=frame.copy()
    out[Mask.everything_below(mask.top_y,*frame.shape[:2])]=0
    return out

def mux_audio(video_only_path,original_path,output_path):
    result=subprocess.run(
        ['ffmpeg','-y','-loglevel','error',
         '-i',video_only_path,'-i',original_path,
         '-map','0:v:0','-map','1:a:0?',
         '-c:v','copy','-c:a','aac','-shortest',
         output_path],
        capture_output=True)
    if result.returncode!=0:
        print(result.stderr.decode())
        raise RuntimeError(f"ffmpeg mux failed with code {result.returncode}")

def process_video(video_path,output_dir,min_subtitle_sec=MIN_SUBTITLE_SEC):
    cap=cv2.VideoCapture(video_path)
    fps=cap.get(cv2.CAP_PROP_FPS)
    total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    step=max(1,round(fps*min_subtitle_sec))
    min_subtitle_frames=step

    os.makedirs(output_dir,exist_ok=True)
    img_dir=os.path.join(output_dir,'images'); os.makedirs(img_dir,exist_ok=True)
    video_only_path=os.path.join(output_dir,'no_subs_video_only.mp4')
    final_path=os.path.join(output_dir,'no_subs.mp4')
    writer=cv2.VideoWriter(video_only_path,cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))

    def read_frame():
        ok,f=cap.read()
        return Frame(cv2.cvtColor(f,cv2.COLOR_BGR2RGB)) if ok else None

    def emit(frame,active,mask):
        out=remove_from_frame(frame,mask) if active else frame
        writer.write(cv2.cvtColor(out.data,cv2.COLOR_RGB2BGR))

    def finalize(sub,end,crop,out_list):
        sub.end=end
        if passes_filter(sub,min_subtitle_frames):
            out_list.append(sub)
            cv2.imwrite(os.path.join(img_dir,f'subtitle_{sub.start}_{sub.end}.png'),cv2.cvtColor(crop,cv2.COLOR_RGB2BGR))

    subtitles=[]; current=None; pending_crop=None; global_i=0
    pbar=tqdm(total=total,desc='processing frames')

    while True:
        buffer=[]
        for _ in range(step):
            f=read_frame()
            if f is None: break
            buffer.append(f)
        if not buffer: break

        changed,_,_=text_changed(buffer[-1],current)
        if not changed:
            for f in buffer: emit(f,current is not None,current.mask if current else None)
            global_i+=len(buffer); pbar.update(len(buffer)); continue

        cur_text=current.text if current is not None else None
        region=current.mask if current is not None else None
        boundary=find_boundary(buffer,-1,len(buffer)-1,cur_text,region=region) if step>1 else 0
        padded_boundary=max(0,boundary-BOUNDARY_PAD_FRAMES) if current is not None else boundary

        for f in buffer[:padded_boundary]: emit(f,current is not None,current.mask if current else None)

        if current is not None:
            finalize(current,global_i+padded_boundary,pending_crop,subtitles)
            current=None; pending_crop=None

        text_b,mask_b=find_subtitle_text_in_frame(buffer[boundary])
        if text_b is not None:
            start_i=global_i+padded_boundary if current is None else global_i+boundary
            current=Subtitle(start=start_i,text=text_b,mask=mask_b,masked=buffer[boundary][mask_b])
            rect=Mask.everything_below(mask_b.top_y,h,w)
            pending_crop=buffer[boundary][rect].copy()

        for f in buffer[padded_boundary:]: emit(f,current is not None,current.mask if current else None)
        global_i+=len(buffer); pbar.update(len(buffer))

    if current is not None:
        finalize(current,global_i,pending_crop,subtitles)
    pbar.close(); writer.release(); cap.release()

    mux_audio(video_only_path,video_path,final_path)
    os.remove(video_only_path)

    write_srt(subtitles,fps,os.path.join(output_dir,'output.srt'))
    print(f"found {len(subtitles)} subtitle segments")
    for s in subtitles: print(f"  {s.start/fps:.2f}s - {s.end/fps:.2f}s: {s.text}")
    return subtitles

if __name__=='__main__':
    video_path=sys.argv[1]
    min_sec=float(sys.argv[2]) if len(sys.argv)>2 else MIN_SUBTITLE_SEC
    process_video(video_path,'outputs',min_subtitle_sec=min_sec)
