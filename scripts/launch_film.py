"""Render the 0.6 launch film on Windows. Requires numpy, Pillow and imageio-ffmpeg."""
import math
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile
import wave

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1080, 1350, 30
OUT = Path("media")
OUT.mkdir(exist_ok=True)
ink, white, lime, purple, muted = "#10121B", "#F4F3EE", "#D1FF52", "#A99AFF", "#ACB4C9"
rng = np.random.default_rng(62)


def music(path):
    sr = 44100
    mix = np.zeros((32 * sr, 2))
    def note(start, length, pitch, amp, voice, pan=0):
        i = int(start*sr)
        t = np.arange(min(int(length*sr),len(mix)-i))/sr
        p = 2*np.pi*440*2**((pitch-69)/12)*t
        if voice == 'kick':
            y = np.sin(2*np.pi*(46*t+2.6*(1-np.exp(-37*t))))*np.exp(-11*t)
        elif voice == 'hat':
            y = np.diff(rng.normal(size=len(t)+1))*np.exp(-60*t)
        elif voice == 'clap':
            y = rng.normal(size=len(t))*np.cos(6700*t)*np.exp(-19*t)
        elif voice == 'pad':
            y = (.5*np.sin(p)+.5*np.sin(p*1.002))*np.minimum(t*6,1)*np.exp(-1.1*t)
        elif voice == 'bass':
            y = np.tanh(1.3*np.sin(p)+.3*np.sin(2*p))*np.exp(-3*t)
        else:
            y = np.sin(p+1.2*np.sin(2*p)*np.exp(-12*t))*np.exp(-6*t)
        y *= amp*np.minimum(1,t*500)*np.minimum(1,(length-t)*60)
        mix[i:i+len(y)] += y[:,None]*np.array([1-pan,1+pan])
    for bar in range(16):
        base = 2*bar
        root, chord = [(38,[57,60,64,65]),(34,[53,57,60,62]),(41,[57,60,64,67]),(36,[55,60,62,64])][bar%4]
        for j,n in enumerate(chord):
            note(base+.015*j,2.5,n,.115,'pad',(-1)**j*.42)
        for k in range(8):
            if bar == 15 and k > 0:
                break
            s = base+k*.25
            if k in (0,4,6) or (k==3 and bar%2):
                note(s,.44,0,.58,'kick')
                note(s+.035,.42,root+12*(k==6),.33,'bass')
            if k in (2,6) and bar not in (0,8):
                note(s,.23,0,.17,'clap')
            if k%2:
                note(s,.12,0,.075,'hat',.22)
            if k in (0,3,5,7) and bar not in (3,11):
                n = chord[[0,2,3,1][(k//2+bar)%4]]+12
                note(s,.8,n,.18,'bell',-.2)
                note(s+.375,.6,n,.07,'bell',.54)
    mix *= np.minimum(1,np.arange(len(mix))[::-1]/sr/1.35)[:,None]
    with wave.open(str(path),'wb') as f:
        f.setparams((2,2,sr,0,'NONE',''))
        f.writeframes((np.tanh(mix*1.48)*28500).astype('<i2').tobytes())


@lru_cache(maxsize=128)
def font(size, style):
    return ImageFont.truetype("C:/Windows/Fonts/"+['seguibl','consolab','segoeui','seguisb'][style]+".ttf",size)


def ease(t):
    return 1-(1-min(1,max(0,t)))**4


def label(x,y,s,size,color=white,style=0,center=False,width=942):
    f = font(size,style)
    if f.getlength(s)>width:
        f=font(int(size*width/f.getlength(s)),style)
    d.text((x,y),s,font=f,fill=color,anchor='mm' if center else 'lm')


def dot(x,y,r,c):
    d.ellipse((x-r,y-r,x+r,y+r),fill=c)


def line(a,b,c,w=2):
    d.line((a,b),fill=c,width=w)


def logo(x,y):
    for a,b in [((0,0),(32,21)),((32,21),(0,42)),((0,0),(0,42))]:
        line((x+a[0],y+a[1]),(x+b[0],y+b[1]),lime,4)
    for u,v in [(0,0),(32,21),(0,42)]:
        dot(x+u,y+v,8,lime)
    label(x+60,y+18,"RAG2G",42)


def sphere(t,cx,cy,r):
    # Fibonacci sphere with a rotating perspective camera.
    pts=[]
    for i in range(76):
        y=2*(i+.5)/76-1
        a=i*2.39996+t*.52
        x,z=math.cos(a)*math.sqrt(1-y*y),math.sin(a)*math.sqrt(1-y*y)
        s=r*(1+z*.19)
        pts.append((cx+s*(x*.93-y*.37),cy+s*(y*.93+x*.37),z))
    for i,(x,y,z) in enumerate(pts):
        for j in (i+5,i+8,i+13):
            if j>=len(pts):
                continue
            u,v,h=pts[j]
            if abs(z-h)>.65:
                continue
            bright=(i+round(t*8))%21<2
            line((x,y),(u,v),lime if bright else ("#7569BB" if z>0 else "#373551"),3 if bright else 2)
    for i,(x,y,z) in enumerate(pts):
        dot(x,y,6+4*z, lime if (i+round(t*8))%21<2 else (white if z>.5 else purple))


def bars(t,rows,total):
    for j,(title,num,c) in enumerate(rows):
        y=645+j*200
        p=ease((t-.4-j*.3)/1.15)
        label(70,y,title,42,white,3)
        label(785,y,f"{round(num*p)} / {total}",42,c,1)
        for i in range(total):
            x=70+i*940/total
            d.rounded_rectangle((x,y+56,x+940/total-4,y+115),3,fill=c if i<round(num*p) else "#303344")


def files(t):
    for j in range(5):
        x=90+j*181
        y=545+120*(1-ease((t-.18*j)/.66))+math.sin(t*3+j)*14
        c=[white,purple,lime,white,purple][j]
        d.polygon([(x,y),(x+103,y),(x+146,y+43),(x+146,y+199),(x,y+199)],fill=c)
        d.polygon([(x+103,y),(x+103,y+43),(x+146,y+43)],fill="#666C83")
        for k in range(4):
            line((x+18,y+65+k*15),(x+113-7*(k%2),y+65+k*15),ink,4)
        label(x+18,y+161,["PDF","DOCX","XLSX","HTML","PDF"][j],33,ink,1)


def frame(t):
    global d
    im=Image.new('RGB',(W,H),ink)
    d=ImageDraw.Draw(im)
    n=int(t//4)
    u=t%4
    for x in range(50,W,70):
        for y in range(165,1200,70):
            dot(x,y,1,"#33384A")
    logo(78,72)
    label(757,92,"CPU   /   0.6.0",29,muted,1)
    line((70,150),(1010,150),"#424653")
    off=round(70*(1-ease(u/.58)))
    def head(a,b):
        label(68,279+off,a,94)
        label(68,395+off,b,94,lime)
    def small(y,s):
        label(70,y,s,45,white,3)
    if n==0:
        head("Graph search","in 77 MiB?")
        sphere(t,540,790,290*ease(.35+u))
        label(540,1150,"LEXICAL GRAPH   /   PEAK WORKING SET",35,muted,1,True)
    elif n==1:
        head("25 real files.","68 questions.")
        files(u)
        small(881,"Tax instructions, technical specs,")
        small(949,"budgets and tenders.")
        label(70,1112,"ENGLISH    /    FRENCH    /    ARABIC",38,lime,1)
    elif n==2:
        head("Two editions.","One question.")
        small(535,"How did the filing threshold change?")
        for i in range(2):
            x=70+492*i
            y=708+120*(1-ease((u-.35-i*.23)/.7))
            c=[purple,lime][i]
            line((540,610),(x+223,y),c,4)
            dot(540,610,10,white)
            d.rounded_rectangle((x,y,x+446,y+300),24,fill=c)
            label(x+30,y+57,"FORM 8995",35,ink,1)
            label(x+30,y+150,str(2023+i),90,ink)
            for j in range(3):
                line((x+34,y+224+17*j),(x+389-j*17,y+224+17*j),ink,5)
        small(1125,"Search each source separately.")
    elif n==3:
        head("Both sources","in the top five")
        bars(u,[("Full graph before",1,purple),("Full graph now",7,lime)],8)
        small(1108,"Eight comparison questions")
    elif n==4:
        head("Full graph","retrieval")
        bars(u,[("Before",48,purple),("After reindexing",63,lime)],68)
        small(1090,"63 of 68 found matching evidence")
        small(1150,"within the first five passages.")
    elif n==5:
        head("What if we skip","the encoder?")
        label(68,689+off,f"{round(60*ease(u/1.4))} / 68",201)
        small(887,"Lexical graph top-five hits")
        label(70,1040,"77 MiB",88,lime)
        label(555,1040,"49 ms",88,purple)
        label(70,1135,"PEAK WORKING SET",32,muted,1)
        label(555,1135,"MEDIAN QUERY",32,muted,1)
    elif n==6:
        head("A stricter","evidence check")
        small(523,"Require context for repeated values.")
        bars(u,[("Full graph",60,lime),("Lexical graph",56,purple)],68)
        label(70,1100,"Windows CPU   /   2 GiB process cap",40,white,3)
        label(70,1160,"Development set   /   Retrieval only",40,white,3)
    else:
        sphere(t,540,456,230)
        label(540,803+off,"RAG2G",160,lime,0,True)
        label(540,935,"Built by Mohamed Amsakine",49,white,3,True)
        label(540,1045,"pip install rag2g",50,purple,1,True)
        label(540,1127,"github.com/MohamedAmsakine17/rag2g",40,muted,1,True)
    for i in range(8):
        x=70+i*119
        line((x,1250),(x+104,1250),"#383B4B",7)
        if i<=n:
            line((x,1250),(x+104*(1 if i<n else u/4),1250),lime,7)
    if u<.23 and n:
        x=W*ease(u/.23)
        d.rectangle((x,0,W,H),fill=purple if n%2 else lime)
    if t>31.55:
        im=Image.blend(im,Image.new("RGB",im.size,ink),min(1,(t-31.55)/.45))
    return im


if __name__ == "__main__":
    frame(2.3).save(OUT/"rag2g-cover.png")
    with tempfile.TemporaryDirectory() as tmp:
        track=Path(tmp)/"track.wav"
        music(track)
        cmd=[imageio_ffmpeg.get_ffmpeg_exe(),"-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
             "-s",f"{W}x{H}","-r",str(FPS),"-i","-","-i",str(track),"-c:v","libx264","-preset","veryfast",
             "-crf","17","-pix_fmt","yuv420p","-c:a","aac","-b:a","192k","-movflags","+faststart",str(OUT/"rag2g.mp4")]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for i in range(32*FPS):
                proc.stdin.write(frame(i/FPS).tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Encoding failed")
