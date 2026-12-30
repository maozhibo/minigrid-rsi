"""Visualize the exact atomic state trace from one held-out layout, without a GUI."""
from pathlib import Path
import sys, os, json
from PIL import Image, ImageDraw, ImageFont
from verify import load, predictor, run

root = Path(sys.argv[1] if len(sys.argv)>1 else "results")
font = os.getenv("CJK_FONT","C:/Windows/Fonts/msyh.ttc")
F = {s:ImageFont.truetype(font,s) for s in [16,18,20,23,27]}
ink,gray,teal,red = "#132f40","#526779","#007869","#ad4c2f"
names = {"key":"拿钥匙", "ball":"拾球", "drop":"放下物体", "open":"开门", "box":"取箱子"}
labels = {"empty":"空手","key":"钥匙","ball":"球","box":"箱子"}
data = [run(("blocked",43000),predictor(load(root/f'7_{g}.pt')),capture=True) for g in "FC"]
(root/'case43000.json').write_text(json.dumps(data,ensure_ascii=False,indent=1),encoding="utf8")


def render(i):
    im = Image.new('RGB',(1110,486),'#f2f5f7')
    ctx = ImageDraw.Draw(im)
    def text(x,y,s,size=18,c=ink):
        ctx.text((x,y),s,font=F[size],fill=c,anchor='lm')
    text(29,34,"清障取物    /    同一地图上的两种决策",27)
    text(831,36,"地图 43000      训练种子 7",18,gray)
    for col,r in enumerate(data):
        left = 22+col*542
        color = [red,teal][col]
        t = min(i,len(r['actions']))
        s = r['frames'][t]
        pos,heading,door,opened,key,ball,box,hand = s
        ctx.rounded_rectangle((left,72,left+522,464),15,fill="white")
        text(left+18,103,["F    固定采样","C    递归采样"][col],23,color)
        text(left+402,104,"第 %02d 步"%t,20,gray)
        for x in range(11):
            for y in range(6):
                a,b = left+19+44*x,135+44*y
                p = (x,y)
                wall = x in (0,5,10) or y in (0,5)
                ctx.rectangle((a,b,a+42,b+42),fill=("#354c5a" if wall else "#e9eff2"))
                if p==door:
                    ctx.rectangle((a,b,a+42,b+42),fill=("#d2f2e5" if opened else "#e6aa38"))
                    text(a+11,b+21,"开" if opened else "锁",20)
                elif p==key:
                    ctx.ellipse((a+6,b+15,a+20,b+29),outline="#be8205",width=4)
                    ctx.line((a+20,b+22,a+36,b+22,a+36,b+29),fill="#be8205",width=4)
                elif p==ball:
                    ctx.ellipse((a+7,b+7,a+35,b+35),fill="#e46547")
                elif p==box:
                    ctx.rounded_rectangle((a+6,b+6,a+36,b+36),4,fill="#685795")
                    text(a+12,b+21,"箱",18,"white")
                if p==pos:
                    dx,dy = [(1,0),(0,1),(-1,0),(0,-1)][heading]
                    ctx.polygon([(a+21+dx*u-dy*v,b+21+dy*u+dx*v) for u,v in [(17,0),(-12,13),(-12,-13)]],
                                fill="#1763a5",outline="white",width=2)
        n = sum(a==3 and r['frames'][j+1][-1]=='ball' for j,a in enumerate(r['actions'][:t]))
        act = "已取到箱子" if t==len(r['actions']) else names[next(d for d in r['log'][::-1] if d['at']<=t)['name']]
        text(left+20,431,act,20,color)
        text(left+190,431,'手持   '+labels[hand],18,gray)
        text(left+388,431,f'拾球 {n} 次',18,gray)
    return im


frames = [render(i) for i in range(1+max(len(r['actions']) for r in data))]
frames[0].save(root/'case_start.png')
frames[min(21,len(frames)-1)].save(root/'case_21.png')
frames[0].save(root/'comparison.gif',save_all=True,append_images=frames[1:],
               duration=[1300]+[320]*(len(frames)-2)+[2700],loop=0)

