import numpy as np,unittest
from PIL import Image,ImageDraw,ImageFont
from subtitles import Mask,Frame,Subtitle,SubtitleImage,is_very_different_from,find_subtitle_text_in_frame,find_subtitles,remove_subtitles_from_frame,remove_subtitles

H,W=200,400

def _font(size=28):
    for path in ["/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc","/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc","/System/Library/Fonts/PingFang.ttc","simhei.ttf","msyh.ttc"]:
        try: return ImageFont.truetype(path,size)
        except Exception: continue
    raise RuntimeError("no CJK-capable font found — install fonts-noto-cjk or similar")

def make_frame(text=None,noise_seed=None):
    img=Image.new('RGB',(W,H),(30,30,30))
    draw=ImageDraw.Draw(img)
    if text:
        bbox=draw.textbbox((0,0),text,font=_font())
        tw,th=bbox[2]-bbox[0],bbox[3]-bbox[1]
        draw.text(((W-tw)//2,H-th-20),text,font=_font(),fill=(255,255,255))
    data=np.array(img)
    if noise_seed is not None:
        rng=np.random.RandomState(noise_seed)
        data=np.clip(data.astype(int)+rng.randint(-4,5,data.shape),0,255).astype(np.uint8)
    return Frame(data)

def build_video(script):
    video=[]
    for n,text in script:
        for _ in range(n): video.append(make_frame(text,noise_seed=len(video)))
    return video

class TestFindSubtitlesReal(unittest.TestCase):
    def test_single_subtitle_detected_and_spanned(self):
        video=build_video([(15,None),(30,"你好世界这是字幕"),(15,None)])
        subs=find_subtitles(video)
        self.assertEqual(len(subs),1); self.assertIn("你好",subs[0].text)
        self.assertEqual(subs[0].start,15); self.assertEqual(subs[0].end,45)

    def test_two_distinct_subtitles_detected(self):
        video=build_video([(10,None),(25,"第一行字幕内容"),(15,None),(25,"第二行字幕内容"),(10,None)])
        subs=find_subtitles(video)
        self.assertEqual(len(subs),2)
        self.assertIn("第一行",subs[0].text); self.assertIn("第二行",subs[1].text)
        self.assertEqual(subs[0].end,35); self.assertEqual(subs[1].start,50)

    def test_no_text_no_subtitles(self):
        self.assertEqual(find_subtitles(build_video([(20,None)])),[])

    def test_pixel_noise_does_not_fragment_subtitle(self):
        subs=find_subtitles(build_video([(30,"稳定字幕文本测试")]))
        self.assertEqual(len(subs),1); self.assertEqual((subs[0].start,subs[0].end),(0,30))

    def test_end_to_end_removal(self):
        video=build_video([(10,None),(25,"删除这个字幕"),(10,None)])
        subs=find_subtitles(video)
        self.assertEqual(len(subs),1)
        processed,imgs=remove_subtitles(video,subs)
        rect=Mask.everything_below(subs[0].mask.top_y,H,W)
        for i in range(subs[0].start,subs[0].end): self.assertTrue((processed[i][rect]==0).all())
        for i in [0,1,40,44]: self.assertTrue(np.array_equal(processed[i].data,video[i].data))
        self.assertEqual(len(imgs),1); self.assertEqual(imgs[0].start,10)
        text,_=find_subtitle_text_in_frame(processed[20])
        self.assertIsNone(text)

if __name__=='__main__':
    unittest.main()
