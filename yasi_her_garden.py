# -*- coding: utf-8 -*-
"""Cinematic garden inspired by Arpita Tech AI, Her Garden (camera/day-night concept).
Independent Python adaptation with Persian text geometry.
A 3-D dark-purple calla lily made of 22,000 Persian phrases, in a white text calla garden beneath a procedural galaxy. Python 3.10+.
Run: python yasi_her_garden.py
Preview still: python yasi_her_garden.py --still 14 --output flower.png
Dependencies: numpy, Pillow, opencv-python. Optional: numba (recommended), RAQM.
Export: python yasi_her_garden.py --video flower.mp4 --fps 30 --seconds 87
"""
import argparse
import base64
import io
import math
import os
import sys
import shutil
import subprocess
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import cv2
import numpy as np
cv2.setNumThreads(2)
from PIL import Image, ImageDraw, ImageFont, features

try:
    from numba import njit
except Exception:
    njit = None

if njit is not None:
    @njit(cache=True, fastmath=True)
    def fast_stamp(buffer,x,y,dx,dy,a,rgb,w,h):
        # Bilinear translation avoids the pixel-by-pixel jumps of rounded glyphs.
        for i in range(len(x)):
            xi=int(math.floor(x[i])); yi=int(math.floor(y[i]))
            fx=x[i]-xi; fy=y[i]-yi
            q0=(1-fx)*(1-fy); q1=fx*(1-fy); q2=(1-fx)*fy; q3=fx*fy
            for j in range(len(a)):
                xx=xi+dx[j]; yy=yi+dy[j]
                if 0<=xx<w-1 and 0<=yy<h-1:
                    k=yy*w+xx
                    for c in range(3):
                        v=rgb[i,c]*a[j]
                        buffer[k,c]+=v*q0; buffer[k+1,c]+=v*q1
                        buffer[k+w,c]+=v*q2; buffer[k+w+1,c]+=v*q3

else:
    fast_stamp=None

PHRASES = ('دوستت دارم', 'بهترین خاله دنیا', 'خاله یاسی عزیزم')
COUNT = 22000
INTRO = 6.0
FIRST_TOUR = 13.5
PART = 8.0
ORBIT_START = FIRST_TOUR + 3*PART
ORBIT_PERIOD = 36.0
FINALE = INTRO+ORBIT_START+ORBIT_PERIOD+1.5
DURATION = FINALE+6.0
BUILD_END = 13.4
BACKGROUND = np.array([0., 0., 1.], np.float32) / 255
TAU = 2 * np.pi


def smooth(x):
    x = np.clip(x, 0, 1)
    return x*x*(3-2*x)


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def mix(a, b, t):
    return a * (1-t) + b*t


# Calla lily (Zantedeschia): one continuous, asymmetric rolled spathe.
# The front is +Z. The two margins overlap at the base and open into
# a deep cup with a high, recurved pointed back and a low front lip.
BASE = np.array([-.23,-.12,0.], np.float32)


def corolla(s, th, opening=1.):
    s, th = np.broadcast_arrays(np.asarray(s), np.asarray(th))
    t = np.mod(th, TAU)/TAU
    # Keep both edges of the sheet distinct; the basal wrap overlaps.
    gap = -.30 + 1.06*smooth((s-.30)/.70)*opening
    a = gap + (TAU-2*gap)*t
    back = .5-.5*np.cos(a)
    front = 1-back
    # Cross sections form a narrow tube, expanding into a cupped mouth.
    r = np.interp(s,[0,.12,.28,.46,.64,.82,1],
                  [.075,.20,.40,.59,.79,1.02,1.08])
    r *= (.30+.70*opening)*.91
    asym = .13*np.sin(a+.45)*s**1.5
    r *= 1+asym
    # Back tip rises sharply while the two front edges stay low.
    tip = np.exp(-((t-.53)/.155)**2)
    height = 1.60+1.12*back+1.02*tip
    height += .19*np.sin(a+.2)*s
    y = BASE[1] + s*(1.77+(height-1.77)*opening)
    # The upper spathe bends backwards and the front margins roll out.
    lip = smooth((s-.74)/.26)
    edge_l = np.exp(-(t/.105)**2)
    edge_r = np.exp(-((1-t)/.12)**2)
    curl = lip**1.55*(.24*edge_l+.37*edge_r)
    x = BASE[0]+.28*s+.13*s*s + (r+curl)*np.sin(a)
    z = .10*s + (r*(.78+.22*back)+curl)*np.cos(a)
    z -= opening*(.18*s*s+.27*tip*lip)
    y -= opening*lip**2*(.12*edge_l+.28*edge_r)
    # A delicate central fold and tiny organic irregularities at the rim.
    z -= .065*back*np.cos(6*a+.6)*np.sin(np.pi*s)*opening
    x += .017*lip*np.sin(11*a+.5)*opening
    y += .022*lip*np.sin(9*a+1.4)*opening
    return np.stack((x,y,z),axis=-1).astype(np.float32)


def spadix(s, th, opening=1.):
    # Slender, rounded inner spike, in the original pink-purple palette.
    s, th = np.broadcast_arrays(s,th)
    radius = (.115+.035*np.sin(np.pi*s))*np.sqrt(np.clip((1-s)/.105,0,1))
    return np.stack((BASE[0]+.19+.12*s+radius*np.cos(th),
                     BASE[1]+.65+s*(1.02+.36*opening),
                     -.025-.10*s+radius*np.sin(th)),axis=-1).astype(np.float32)


STEM_LENGTH = 6.50
# Just three naturally staggered, upward-pointing leaves below the blossom.
# (attachment, horizontal reach, vertical rise, depth, half-width)
LEAVES=((.43,-1.30,1.85,-.20,.47),(.48,.95,3.30,-.48,.58),
        (.65,2.32,3.70,-.35,.64))
CALYX = 5


def stem(t):
    t=np.asarray(t)
    return np.stack((-.23-.25*t+.15*np.sin(t*5.5)-.07*np.sin(t*9),
                     -.12-STEM_LENGTH*t, -.16*t+.12*np.sin(t*4)),axis=-1).astype(np.float32)


def leaf(t,q,side):
    t,q=np.broadcast_arrays(t,q)
    attach,reach,rise,depth,width=LEAVES[side]
    start=stem(attach)
    delta=np.array([reach,rise,depth]); neck=start+.12*delta+np.array([0.,-.07,0.])
    u=np.clip((t-.18)/.82,0,1)
    across=unit(np.cross(unit(delta),[[.65,0,1],[-.65,0,1],[.40,0,1]][side]))
    shape=np.sin(np.pi*u)**.80*(1.48-.81*u)
    shape*=1+.045*np.sin(11*u+side)+.018*np.sin(27*u+side)
    center=neck+u[...,None]*(start+delta-neck)+np.sin(np.pi*u)[...,None]*np.array([.10*(-1)**side,-.17,.16])
    p=center+(q*width*shape)[...,None]*across
    p[...,2]+=(.14*(1-np.abs(q))*shape-.075*q*q*shape+.035*np.sin(15*u+3*np.abs(q)+side)*np.abs(q)*shape)
    petiole=start+(neck-start)*np.clip(t/.18,0,1)[...,None]
    petiole=petiole+(q*.013)[...,None]*across
    return np.where((t<.18)[...,None],petiole,p).astype(np.float32)


def font_path(explicit=None):
    candidates = [explicit, os.environ.get('YASI_FONT'),
                  str(Path(__file__).with_name('font.ttf')),
                  'C:/Windows/Fonts/tahoma.ttf', 'C:/Windows/Fonts/arial.ttf',
                  '/System/Library/Fonts/Supplemental/Arial Unicode.ttf',
                  '/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf',
                  '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                  'DejaVuSans.ttf']
    for p in candidates:
        if p:
            try:
                ImageFont.truetype(p, 64)
                return p
            except OSError:
                pass
    raise RuntimeError('No Persian font found. Use --font PATH_TO_TTF (e.g. Tahoma).')


# Embedded, pre-shaped Persian glyph masks for systems without RAQM.
_FALLBACK_MASKS = (
    (
        'iVBORw0KGgoAAAANSUhEUgAAAvwAAACtCAAAAADpfvQoAAAcVElEQVR42u1daWAURRbumWRyX4RwBAIESEI4wiESLkGuXRdZAV0Q'
        'FxEUdZVFFEVX3FV2RdT1Ak9gcdcLEBA5FEUW5BZWDjkSjhwcSYAQQkLumWQyM70/EpJXPV3d1ddM4rzvV6ZT9er6uvrVq1evOK5p'
        'YC/fiEscAuEBmJtIParB34E4LAhfIn8Nkh+B5EfyI5D8CITv6fzIfoTPzvxIfgSSH4FA8iMQSH4EAhe8CMSvc+YPwnFBoNqDQCD5'
        'EQgkPwKBC14EAmd+BOJXRH609iBw5kcgkPwIBC54EQic+REIJD8C8WsiP1p7EDjzIxC44EUgcOZHIH515K91IfkRPkp+zo7kR/gq'
        '+aHSj9YehE+RH0O2IZD8SH4Ekh+BQPIjEL6z4G3W5DdN3nC55vqeOeSqvft7p8srz7ybgIxDuOMncC/RhWbcjo6H6xuRkwqmmDcc'
        'dQ/tf8ORRrhhJyD/lebbjC4FDa2w3d7wMVjX2LalhhYfs+BQcXXOyhHkt2jKpss1hbtnozbZVLEVkL+o2bbCkg6bEVv/9G/gIf8n'
        'A4u/v6y+kHWhjQ/jj9Y/vNgfadY0sQnwo0KljJAlM73ciicgzfkVdQ9jq+DDogjDSn+qsZSfg28+TChseFh1m09Sy/u0kMMawA+7'
        'OhGjzvOVSd5txVGC/BV1isZc4iE/1ajCRzhBKV/UPww4Ax4WtvFB7jcBWsjhM8gPNTaoyBU8z/NHLN5sRICL5PmtHMdx3Dry4YdG'
        'lX6cKGYgJ/LmLfU56jcFWsjiX3CMgpXnv+tyXdbXvdmIWJLm/Fi3tTzP8+sMKrwvL8bzE8TDUouPcb9J0EIW78MxilJs5fjyZlbn'
        'cC82IlhA/kEcx3HcRvLhcoMKn0UWc0K0Rn19ivoytGiSO7yKd7nuO/vHhgZ9Fu69RtgyyDad5jiO434hEx0zaqTJn63EHtY/9RHI'
        '0aJJ7vAqJH+7b9aAMe682Iut+JL4taXObLXOAR9aNxtUdhn5s0TsYf1Tn0ATooUcXoQf50RFWWcKPu13eq8VYXmgHtabzXgX1s6w'
        'Pd6hZC/Um3uyiYe2UN8hfxOihRyeg/VMUZZ3M9nK/Bbea0bf8oZqOO5pMAKBJe/Xhn1rzReIXrij7unLxMM1vqT1NCFayOBJdxMh'
        'M1oVkM381Ivt6HG6vhIFY4Aa9696G6jzbT/jir4H9sEP9Q/DL4OHlV18ifxNiRbSeAxWc6jCzOMEX7jferEhfg98m28v3j8vjPwi'
        'LMuorMr4qKehRb/W2AMZ0Tcf9q9oeFg73vPdEXDPBK8NRVOihSRmwFqOUpr7Y7KVOWGcT2KO9ea8H934sNfZ+odXR3q8QqkfFfOn'
        'vdcfzYUW97lvDilZaJL6Lv+eb5Kfi110tKQmb+3viIf+07fk24v2PePpxW7c/LNgt8Mr9gdpWpjkVlE9+nfvFBPKl5eXnU9LM9DX'
        '+O6N8MdmpdmH7SEWks7UYxzCmwi5e8bo+iFZ9mev1UIDLYKnrC0m3pwrHww3ylhxJyznPuX5l5Dv+GEz8s97MA3/TznwY/WiT4Va'
        'WiR9VMa749KsAENqORoWMkN5/uAMsp6zkYLeQxsHMRbjvFcTdbRI/srFiyNnmhG1HKr1wMdgJ1HLGzHIQe/hhyZjY1RBixZLHTwd'
        'G1rqX8lbYQFz1EhYTFZyGVLQe/gjMRRF/l6simJaTCnkJZE/RPc6pkD5z6r6wpE7+Y4U5KD3tI1yXpPpWs+qKKNF6Ke8HKy671wk'
        'afd/GUXW8UfkoPfwCTEUS7xZFUW0iP2Fl4fjAQXF37Kxo2yajlD6K3r0uPYNvaB37opEHqvCCGIkshTkDBk6998bd/9v59dvzexu'
        'MuBFlKRFUh7PAvsY1rJ7b+L5lfIGAij8TXWtbEFqa8dM2ucMx5E3x4YjlxXDlMurcdP1G7fWBrLlLe6mQ13YadH1Ms+GMjY/lZ7r'
        'XTzPu26RSxelxwbtdLKK92nstUX1LjH/e+03IchnZXiVGAnGba4/ZAhZ5tqUqL0urLRom8uzIo3B4J+8pt7StFN2XaLLSb/dRA3P'
        'atzpOgg+dK8jnxUhmbQPsmRJPCBGs5qXtO9XstEi6BDPjldlW7PSybzRYdbFMNyzlqjhvZq6LLxWq/XVl0GcnL/BQOBHKik826XZ'
        'EZ+NFqsUcJ939JFewn7qcDtPLQE7SPyl6maSVt00TVo/4RHbA+msDC8RIyGr9votoxPtdDutlWGhxUx3gh98eVRyi8C4flM/z3f7'
        '5zbJAvu5FO1xV4C0G1W3MvK6fhvrbwJBBchmhehBDMRzclrvFqlp9oTWKHcMtEgSfngq3+0A3s1pWcJKjZYskfyMHJSpXxFI+736'
        'Zs7Sz9YPVH7+K2SzUpxlnyc5y1ZpJWOHVt84WVqYfhIUuVLgxuD3Iukowf8kWWB8DZFY5ijFFX04659JFNpLvaRAWP0nkMwqbWX1'
        'kRslj2+a18ip2Frdg2Rp8ThZXuHd7jLuuCEWlYlN05JhNDx3sF9DMyfrFSHqNiinT7Pj3pJtr9+baDJM/NTls4ZIb4D0Iwait1TS'
        'BfILzMka6ytDi9al5K5cZzEZqRVEovWSBcaQHh7SXhUwoOphDa00HYFllqs/vvQ83NRofscDTvE8z5fvf/+hvkp80F+6l9G08gnP'
        '865zG/4+sbOJZTqTdNQd7ZQnf6HGcFsytFhOFHa0NaWihC5T21qyxIWEyI8k08Iwqye1NHMMUaj66NRb2FXWJoiQRlNbzbHprLmC'
        '7bzj4IJUhle90SZftv928SRvwXH4hC4quoDFtrheY4dI0qIH4cScTnVqeZYQ8qRkgRFFxJ6w5Cz8M0iZqamZ/+N10aBg3V9uduQf'
        'AjvhIdZct9elv/7l9LYyKYvlV3ODYBXOSH9EGDBCY49I0YII8XOV7olm3sOzKygvENV/RCrpXnheRlMrCfu8K16llE5Qyl3Njvxz'
        'YPW7s+ZqHC/XcUnX2tZQPCXqvwn61LiiZF64Bmx9KCE0MnnaJrvg+R6NPSJBi77QKm+VihrVhaiV9P5DWBHzm7IdvnvamnlMj/CA'
        'E6GQ9s2O/J+D2pcwr3u/Y1X1IGNv0BKthl1Ic4Q0EaPFpw+++Y/uOwTs1xp5hU6LjewnHZcp+KLOJ6rfVSLltyzdyQbCkUnt+uEf'
        'cH3U/AyNp0H1/8u8KoTKzItSKWex7OAQ4zCPkmgK6QQEVGPTW/pO/VRamD5zuoe6o6C9jf2qhfAS1n2+9SBdlbZWBhI+rCpD9K2F'
        'q39v0rhrRxWZwpxqViy9mHXsD1nWsm1dIvckCbVowgC/gdwO+DvJ/mTDaNFnu9stgjSsUqChEFsdPzMKdWjky2ssU44MjuribqED'
        '9y9XLQhSnGu4qhhgcD6vlfTihgu/vzB9figRcybAih4KkJgRef41A2nx2+MM61KOE4QZ6SCdtpUVLjMkEv8HCtV44pnwK9mhTkYJ'
        's5HWUMTn8jx/8W6l2Z6GPRDNmmsNsykD6kcTmMaUojpCb+NSN+NEaA5sR57JQFqYp+fxPP+LrJWXOKbzB5nEKxgXE0thOq2R9U4B'
        'WdWqDqIEweos8hr3O1ysHyqFXqVrVB0ihC4mkpc5tGdzeH0UJmsty8en3P//e10PwgtoQRDd9UXS/FLuKZecDH4rVJdkEr8Pf0jU'
        'XsPVLO6AekqgqlATbah186jOs7t+Mhxzcomi48Sp4O9DrJkSoenugFTKfpA156nJCDW3k1gKGAMqU+QD+x2x/pyoLy0Es3z1G10f'
        '/EleyC7wt9wq5NQ+8GME/atSoyf5iYNjqshPzFO8l7g/9OcG+5j/3KyZ7F/9aLicO8Kai5iaJL1w4YyXV0NNdsZOm05uAh4pfFts'
        'qUecmBrjdVpwHBcDlvFpcomJ4OP9mEyLfLzGVgbYtDpIj2gCas+UatLawX6u/w6YjfnedWjguiA9hYKU2yXSQbfmh0X+D0OVXRef'
        '8fbruN8ioIU6h62iXLAik0u8vhL8GMk28wdppI0dmnF7q9L54Q/vXGjz1zUCOrB7ekNvW/lDdDeXcqOYdaX+4G+pJUU2+FvsQMod'
        '4O8N4l+QT3Sc+gW0UOmtCJxvwuXWk9atFF3UQLWHuP4zTk3wHeL0RJwXqB+z5VWBmnOVnfwDoVpSyZipTytWXalNRwrBhTgnM6HB'
        'GDqU80Jf25jmTjW0UEl++LbLuUBx8Oj+LZ5Z8HLnZZdaMoBdziV7nvuj037v9gl1MedOZZyZqdOw8PJg+rslSX64VS9ivg4cDMaf'
        'ssKu2EZZaGunhUry54C/ZefV7WDQEiI8M/PnwR9qNEXCLJ3g6ftsLP/c4b7TuJk5e094BO8Cay7iPpczkgtxVvKX02a3es0DfF+P'
        '0NbN0CDfPUBPWqgkf4US/bwUzCKmvp4hP8HdSI0t5My3e5b7I44/727Zsf7Enh/+yGfMFAkpXXJdKukwuKTIVU9+qAdQr+6Cyp6l'
        'p560UEn+SkVEha4x3TxDfpPW5XMp8cujLs2xq3eLjfGxWnXkL2TM9HsLTT8QImIA+FFgl0hppimSdejF8gHJhg3ooyctdCC/XTb1'
        'KfB3PJPOr9XaQ9pn1PjJFRCTxJQgj1E/4OnMqbK9KI1AIharlTHXJKL5ku8WVN8lnbuCwd9F7v+Gi7FiqhBooknSkxYqyR+giFqn'
        'Wciv78yfRJ/F2cATXIua6SHq+z+SvTicQV+VxG+JhRWjl2DYHczkJxYHRVIpW0urXx0p8ymd/HF60kLSg8yvQ/u49jFRLSIDAizm'
        'alt1Sf7VK2eznRzHhdK0Y9k5q6NnyH8bzebAjHRiB/CFz6s8QH2/aQu6MCpiUiAjsTJ+tO4LZv1Ymu9mrlYHafJDQyHdppClH/lJ'
        'WtDIHzNoYI/kBLG1dfXZX/bsAeR3XZYtstjauBcQ5RHytxwOJ/EsNSJIW1/cK88YTv2QGU8nMqoQkmhDKDAco5Pgo8QvmxSD2lLH'
        'TQhg3rCJ6EehlI8ECfjWtNeTFmLk9x9+9+8SqAKC+vV7BH6j8uV1fq4iRP4F15X8j0MB2RVqRGxxESrh3F3fGUv99k88Jr2R3JdV'
        '0mxyzoplyjQglfmNIV3epWKpRYIVbbpT+n2m78Nf0Y38srToueyGkmi1/C6GQkGcQ6oJrTvPdD6CCe2IgEFr1AkRBMyuGGIg882j'
        '19jlOrqUMWBlOzK0Er+aKde3PGtM8Zhq5jCU00C6FSK2FyjnOnX5GQeTmQ2kxbjdvEL8k6FUcCqKqiJ2gUIXiCYZGs+4aiQCTPDT'
        '1XXVPEFDyw2zd3Z9helWBEa/trXCm5P9GDINFmSSuEBRcLLWJvGROCQTQAn6mfGTqG+bzEkPnWgxaC+vGBMZigVBQK9QP/uyof+D'
        'c22vslyCaiEPv9mjVCqIghmUd75lhMEzfu5+eucSH2HnJDXvLFOcUUu6MNMU6psqcDXlH6RKvR8mE1uqEodqs2i7t6EwVYxBtIj4'
        'XDn1eSdLGLk0hmNFxPv9tliKhTzPV7wtex69neAN3qqWlm+6NTZ7ss7M7/P341Kd+2N7IoSkY7788c5n3UP/2eVrvcL9tlnK2ccg'
        't+sKc2jqWD+oZYjuUpCyVlLOK/hLn5rVhRbDc1Rwnz/AMsa5DJdUhEOpH4hNkXUfSdcPU6TsHiFPlwpqOFYtM1tXiUSKnx6gF/E7'
        'PbTqqmTXVj9j4s6Rj9KnStO/03oxQa6VXaVXHG+LZDop6rAY8oN7yv2i865pOqFhvySW5itS0FJ/efInGkKL2U413Je9daDOFszw'
        'slh46dUROEBRvnKq+PfGPPjdIrdBVE/P58UaXPTRMD+tvDf3fvQ/2bKWhGSOjCJVpza+O5RmXzENW15NkeXa9ST9XsOUXeI3jT/o'
        'XtCwU6JBZGe5ubVbJpwgLzmJY+ngk3e6T/7+Q4g7XjrqSIuGwl5aqHKxxuA02BLsAm6mBiJwgYZ/McPt36MJb3Y+/Xjaqbz8Bh8E'
        'U0zHLin9hom4sN2v/o4j817xQ1A3/rtnX4ZKmQHJKSmpA+S9RK/NW81xHPeiyJXE1sNHz53LKSpvPFxpadmpc1LqwBhJiSVH07Nz'
        'rhbegDblgLikfuOG0I5HFm/Zd7LBIOjXIXngBJpLcdn2nacyi+srFNKj18jxgoXWt6IhHga7mYoufrP/RG69UdQS2757796CvmpV'
        'pB8tbrZ7kcqofvuHMyQavrfx78XUMDo2sJz8ym295X9CzNmrsqy6usbPEhQVSZuNDw/ScAC380lqCPrS48fOZGYWscvy79C5S+eE'
        'XklMUVlsH7xWVmf9pn+4HDeqamvDWzpr7JGKPK5rKqzVdocrOsZRa4mUPxZceaO8lrcEtoiW/d45rlfY7YHh4VHuQvn+x8Vy+F0W'
        '060cRSV2V3BQaIxY5UKt+tGifiimqY1oyXRjBqzfRfqgAPK7b3LNFnVmDZMb9ppHtRw+v3jPd7TttqiRIzmOq8rNy792rfBGaUlZ'
        'VZV7SYFhUdHR0dGt28a2jW3LHovI+ek/bhrF0o5Tz2/4t1bXqEBlO4hhzG+Wfyx1P+3r4+INXS02Ffq3pZ+P4m260yLVxqtDCVNM'
        'HGhLuJP+oeclAia2KlFXwT9z2jC+lr2sqqL8i5npJ08cO3rs5OnM8/llDlVVtn8G1fMJvGpUuVRkOuHi9UcJzSWnk12hJKvutAi+'
        'IGrEPPnxs+NT46OCzQFhMUmDxz/x1vpTNYI0bzMxCJqRurGYhNy3jT9W18j3NdtkJtl4j6JisYAo21SLuv975XmsXX9gfknLmKVO'
        'o3bvRwrrd1F3WrwhMgYr7xFTd/2S739nb2MAQjvT6dhucNeGrmRmSRhQ+6szRa3Q4U6qfhc9SP2MZ9z8e1rlqZS1mBumPNMsMmaL'
        'FObNY035Ib13IxW2bo/etEhx+7RfmiPlRxIw+LltVVSLpDueBJIlvMPSJcIiJx9T08hFutzHFr3VQ8yvWSsanCDlqippa80ct1Jp'
        'pjUcx61jS7rFFHCOLeUGKX+c26oVVfAzvWnxjeCftvny2/iBo948y5ez3YwNt+9foCc7KrUfaFmoVDvkS3Xbjp2cZzzzHTsfoTl1'
        'dj2rQt5qP47jIjOVZdoXyHFcLNPLlh7NcQOsLCm/kL5Dd5KildHLOtMiSbDEOdGNkRMJQ9mSQeHD6OmgF6XIgc6EdcqWYts6cboh'
        '5JUKQ5lfu+tJqQAwwR8qXYW6FtbNbomKXts9dZruQIZlTlorjuO4++Tr5ZTdP7pTSd/O1JkWy8j/bg/n9MUiNmdBbidIJ3pkr/96'
        'dtPL+Xv1bUTUC/lGMb941RTZ8BJ9vlMk8nLDId5Oh9hzfXLzg39bkexrUr+fNrFSJmHeCPm+TVZQx1v1pUUI6cFyJERn7vvlybgt'
        '3ARUra+JJ4lbdJmpjdmPB3B6I2D6LqfuxC/dMu8WNg/1lOXME2TlImDm9nu2kC1XPlAHOu+SXpw831Dn3kclja2vMM2kfnOuMTbN'
        'ZtGXFuPI0dD96rWpULxUgPVNsBq0RKYhi+X87yq/HGvQldHt5h3VkfjZq+bcqsRLKHjSOhardvpfBGuHkFkH5DWD7HnEpGeamkW3'
        'hi6Dx/xMM87TEha+1o61bWFz2VYnB3SmxYdEkj/pTRgzNOIUSA02PIQhGRC/60OfZlIm4ar9b/4mkDMQsTNWFWimvTNj3V/HRqv5'
        'ig58foOEFu84/cVjov6bcQ9+mkV/ASq2/cU9iqTf+I1in5ribx4XehCZhq0QOYtT/MUfFA2EadA/00QGtfy/xE2J7+hKCxN3HnpC'
        'X0hy6syWRz4GP17/q15ig5J7JMXGxsaEBAYFuBz2yrLSgiuXsjKyHZzhMPUYeGv/3urOtdjPZ2Zmnk63aVp+JHeLb98uJjIyNMDf'
        'n+Nrq6oqyksKr13OO5cldZw6LDmhY7s2LVtEhIYEWvxNHO+wFl0ruJZz5sxFigeI5daUHt07RESG8o5qa/mNwis5WekXxNO2G9yz'
        'U8e48ODgwFqbtSAv58SRDJfylkUO7Nktvk2r8ECLs9pWfPXq+TOnzzo33APtbl/rSQtTGyJCyxN63z7V4iy4k6A2Pp/7lcDSPTkx'
        'KTExhjF5RcHl3Nzc3JxcJ4dQhA4XgbZgb6XrpbD+RABi51d61/09eB/H2l8N97natDSO47jg2Ni2sW2jIyLCIyKCLRZ/f4sf53Q6'
        'nI4am9VqtZaVlJSUFhcWXLUhi1ViNtSUd+h8IfJj9M1jHTCJUL364lgilIH0XHtIZ+lLoPBXdRaeQPg+bcSxRCjEv4m9wJY6S98A'
        'pU/QV3YkceitthuOJUIZBhA2qs16i98OpffUVbRlB6H0LMexRChDwBGCQcP1ln8QStf1AhI/MpJAWVscTIQyLCcYdFR3+WnweIKu'
        '3Bf40/4JxxKhDA+TDJqqewHnWJwK1HyxviZrvsuEg4lQhNGkq3+Wv6Hkv6af2Ijtgg3mrjiYCEUYLzjmMk7/IuBBiSLdpHYUxn6c'
        'gYOJUISpAkflrQaUcRKuSfUSOkrooroMBxOhSGt+R+CIZ08yoJQDrL6U7DC/JHSuOxSAw4lQgES3cLgvGlEMEanCoofEbgfdjvO0'
        'x+FEsCNwvtsBsR8NOaJBXGUQrV1ewHy3E6DF3XE8EQpWuu5RIQraGFLSUlhGvGZxd7qfALIOwfFEsMI04YDIKZ3RxhT2Miykv0Zh'
        'qTtEjl3egSOKYET4oxlisSiMshXOgaX8TpOo/pvFTnyOwSFFMMFy11rxQEBPGlXivbCUBzQIGrND9NjwSBxUBANiH1xLuwV0gWGF'
        'EvEcn1UrJWxWmmi9r/bHYUXIof3kd0/Q4289b1zBxA2gS9TJGLC0XLzipzrhyCIkJ/yx89dKRgK2TTaucH/iWG2cCglxU2f0oPzr'
        '+/vLcHgR4khMSUxM7C53l2fhhJ+NrMR18JodVMz8p+gBkRzz0ZETQcVnLBGOdnYwthLwsMwVpZm30+t9aTgOMIKOx+WpX/2M0dMn'
        'PG/lClaY+Y/Uin8eieOLkEBfWe7/0tPwSrwFy+ulMHMQxTyVPx5HFyEJP5nAu/kPm42vxCxY4kSluUXvVHJ+EIGDi5DBbsn4zgtD'
        'PVGHMcQ9S0pz9xep+MFbcGQRsnidTv2SN9p5pg4dtB06cdudODcZxxXBgPE06l+cG+apOpjg5RQ7FGd/SuC6P9uCw4pgQWtxC8+G'
        'iX4erAScuy8ozt0SXs177lE8soVghfvtz85dD3vYSLgGbkwpDzvfaCrdPdGMI4pgxmrBgZVVD7TxeB3+BmugfK06tv641vspOJwI'
        'JQDe9Fe+ea6vV/wBJmgLMWK+xPPVm+4NxMFEKMMAnud5x4XvF46P9U4F/DnuNPzdW7EE13u9tm4rx6FEKF5sfnD+3LkLtV6tgxke'
        'ld+OY4LwJcBQIwXYHQhfgZnjuBPgd5tW2CcIHyL/cW1KPwKB5Ecgmh350+GlFHjiHOFTOAxWvNnYHQgfmvm5Q+BBQkvsFISPkp9L'
        'xU5B+Cr5B2KnIHwJxUDp/wG7A+FLgDdUFGN3IHxI7SH0nuhE7BWEj5KfG4S9gvAh8h+Gj0ZgryB8CRmazvEiEM135uf2gUedMa44'
        'wpfIvxc+w8tUEEh+BMIXAGOo5GF3IHxo5iem/g5dsV8QPkT+faj3IHwN/m4zf9m+nT9ivyB8CZd4nuetP74w0A/7AuFjWF17cNFI'
        'DLuG8EXEhWMfIHwL/wcpB/bv8gaOAQAAAABJRU5ErkJggg=='
    ),
    (
        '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'
    ),
    (
        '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'
    ),
)

class Sprites:
    # Real glyph masks, with correct Persian ligatures and RTL direction.
    SIZES = np.unique(np.r_[np.arange(2,96), np.round(np.geomspace(96,4200,160)).astype(int)])

    def __init__(self, path):
        self.images = []
        self.cache = {}
        self.cache_bytes = 0
        if not features.check('raqm'):
            # The three current phrases are pre-shaped in RTL before embedding.
            # Each mask is reused at many sizes, exactly like live font rendering.
            self.font = None
            self.images = [Image.open(io.BytesIO(base64.b64decode(s))).convert('L')
                           for s in _FALLBACK_MASKS]
            print('Persian text: built-in RTL masks (RAQM not installed).', flush=True)
            return
        self.font = ImageFont.truetype(path, 800, layout_engine=ImageFont.Layout.RAQM)
        for p in PHRASES:
            bb = self.font.getbbox(p, direction='rtl', language='fa')
            im = Image.new('L', (bb[2]-bb[0]+8,bb[3]-bb[1]+8))
            ImageDraw.Draw(im).text((4-bb[0],4-bb[1]), p, font=self.font, fill=255, direction='rtl', language='fa')
            self.images.append(im.crop(im.getbbox()))

    def mask(self, phrase, width, angle=0):
        k = (int(phrase),int(width),int(angle))
        if k not in self.cache:
            im = self.images[phrase]
            h = max(1, round(width*im.height/im.width))
            im = im.resize((int(width), h), Image.Resampling.LANCZOS)
            if angle:
                im = im.rotate(int(angle), resample=Image.Resampling.BICUBIC, expand=True)
            a = np.asarray(im, dtype=np.float32)/255.
            yy,xx = np.nonzero(a>.012)
            entry = (xx.astype(np.int32)-im.width//2, yy.astype(np.int32)-im.height//2, a[yy,xx], im.width, im.height)
            nbytes=sum(v.nbytes for v in entry[:3])
            while self.cache and self.cache_bytes+nbytes>180*1024**2:
                old=self.cache.pop(next(iter(self.cache)))
                self.cache_bytes-=sum(v.nbytes for v in old[:3])
            self.cache[k]=entry; self.cache_bytes+=nbytes
        return self.cache[k]


class Flower:
    """22,000 persistent text particles on a continuous 3D plant.
    Growth, wind and camera are deterministic functions of time.
    """
    def __init__(self, seed=728):
        rng = np.random.default_rng(seed)
        self.rng = rng
        pts=[]; buds=[]; cols=[]; lums=[]; sizes=[]; angles=[]; groups=[]; progress=[]; pivots=[]
        def add(p,b,col,lum,size,ang,group,g,pivot):
            n=len(p); pts.append(p); buds.append(b); cols.append(np.broadcast_to(col,(n,3)))
            lums.append(np.broadcast_to(lum,(n,))); sizes.append(np.broadcast_to(size,(n,)))
            angles.append(np.broadcast_to(ang,(n,))); groups.append(np.full(n,group)); progress.append(np.broadcast_to(g,(n,)))
            pivots.append(np.broadcast_to(pivot,(n,3)))
        # 14,800 phrases for the spathe; 800 for the inner spadix.
        n=14800; self.petal_count=15600
        s=.012+.988*((rng.permutation(n)+rng.random(n))/n)**.64
        th=(np.arange(n)*2.39996323+rng.normal(0,.009,n))%TAU
        # Fine longitudinal veins, both rolled margins and the rim.
        m=1050; s[:m]=rng.uniform(.10,.99,m)**.80
        th[:m]=rng.choice(np.linspace(.28,TAU-.28,11),m)+rng.normal(0,.019,m)
        s[m:m+780]=rng.uniform(.965,1,780)
        e=slice(m+780,m+1500)
        th[e]=np.where(rng.random(720)<.5,rng.uniform(.001,.12,720),TAU-rng.uniform(.001,.12,720))
        s[e]=rng.uniform(.35,1,720)
        d0=m+1500; droplets=60; each=5; nd=droplets*each
        ds=rng.uniform(.48,.97,droplets); dt=rng.uniform(.15,TAU-.15,droplets)
        a=rng.uniform(0,TAU,nd); rr=np.sqrt(rng.random(nd))
        s[d0:d0+nd]=np.clip(np.repeat(ds,each)+.012*rr*np.cos(a),.02,.998)
        th[d0:d0+nd]=np.repeat(dt,each)+.018*rr*np.sin(a)
        rim=smooth((s-.91)/.09)
        edge=np.exp(-np.minimum(th,TAU-th)**2/.020)
        throat=np.exp(-((s-.40)/.25)**2)
        vein=(.5+.5*np.cos(11*th+.35))**18
        purple=np.array([.32,.105,.65]); pink=np.array([.62,.24,.68]); lip=np.array([.58,.33,.93])
        col=mix(np.tile(purple,(n,1)),pink,(.47*throat)[:,None])
        col=mix(col,lip,(.36*rim+.27*edge+.09*vein)[:,None])
        shade=.85+.14*np.sin(3*th+1.2)+.07*np.cos(9*th-2*s)
        lum=(.54+.17*rim+.13*edge+.10*throat+.12*vein)*shade*rng.uniform(.74,1.15,n)
        lum[d0:d0+nd]*=1.30; col[d0:d0+nd]=mix(col[d0:d0+nd],np.array([.77,.57,1.]),.32)
        size=rng.uniform(.045,.078,n)*(1+.12*rim); size[d0:d0+nd]*=.64
        p=corolla(s,th); bud=corolla(s,th,.035)
        ang=12*np.cos(th)+rng.normal(0,5,n)
        add(p,bud,col,lum,size,ang,0,s,BASE)
        # Inner spike, with a small, rounded tip and tiny text-grain clusters.
        n=800; u=(rng.permutation(n)+rng.random(n))/n
        a=(np.arange(n)*2.39996323)%TAU
        p=spadix(u,a); bud=spadix(u,a,.035)
        col=mix(np.tile([.54,.20,.63],(n,1)),np.array([.82,.48,.87]),(.25+.35*u)[:,None])
        add(p,bud,col,rng.uniform(.47,.80,n),rng.uniform(.039,.062,n),rng.normal(0,5,n),0,.30+.50*u,BASE)
        # A tapered, slightly ridged stem; stem grows from the ground upward.
        n=2100; t=(np.arange(n)+rng.random(n))/n; ths=(np.arange(n)*2.39996323)%TAU
        rad=(.033+.030*t)*(1+.07*np.cos(7*ths))
        p=stem(t)+np.stack((rad*np.cos(ths),np.zeros(n),rad*np.sin(ths)),axis=-1)
        col=mix(np.tile([.12,.54,.23],(n,1)),np.array([.54,.87,.32]),(.5+.5*np.cos(ths-.7))[:,None])
        add(p,p,col,rng.uniform(.42,.85,n),rng.uniform(.069,.114,n),rng.normal(0,6,n),1,1-t,stem(1))
        # Leaf edge, midrib and branching veins, plus curved leaf surface.
        for side,n in enumerate([900,1500,1500]):
            t=rng.uniform(.18,.995,n); q=rng.uniform(-1,1,n)
            pet=n//18; t[-pet:]=rng.uniform(.005,.18,pet)
            k=n//8; q[:k]=rng.choice([-1,1],k)*rng.uniform(.95,1,k)
            q[k:2*k]=rng.normal(0,.022,k)
            q[2*k:4*k]=rng.uniform(-1,1,2*k)
            t[2*k:4*k]=.18+.82*np.clip(rng.integers(1,9,2*k)/10+.105*np.abs(q[2*k:4*k])+rng.normal(0,.007,2*k),.01,.99)
            edge=np.abs(q)**12; vein=np.exp(-q*q/.005); branches=np.zeros(n); branches[2*k:4*k]=.75
            col=mix(np.tile([.07,.58,.22],(n,1)),np.array([.57,1.,.42]),(.18*edge+.24*vein+.12*branches)[:,None])
            col=mix(col,np.array([.15,.84,.48]),(.12*(.5+.5*np.sin(t*7+side)))[:,None])
            p=leaf(t,q,side); pivot=stem(LEAVES[side][0]); folded= pivot+(p-pivot)*np.array([.10,.23,.13])
            add(p,folded,col,(.47+.17*edge+.20*vein+.12*branches)*rng.uniform(.76,1.17,n),rng.uniform(.075,.132,n),np.full(n,12 if LEAVES[side][1]<0 else -12)+rng.normal(0,6,n),2+side,t,pivot)
        # 397 phrases make the short green stem-to-spathe transition.
        n=397; t=rng.random(n); k=rng.integers(0,5,n); ths=k*TAU/5+rng.normal(0,.23,n)*(1-t)
        rad=.040+.040*np.sin(np.pi*t); p=BASE+np.stack((.03*t+rad*np.cos(ths),-.14+.28*t,rad*np.sin(ths)),axis=-1)
        add(p,p,[.24,.65,.27],rng.uniform(.45,.87,n),rng.uniform(.058,.096,n),rng.normal(0,7,n),CALYX,t,BASE)
        for i,(p,b,c,g,prog,pivot) in enumerate([
            (corolla(.90,.90),corolla(.90,.90,.035),[.50,.24,.77],0,.90,BASE),
            (leaf(.56,0.,1),stem(LEAVES[1][0])+(leaf(.56,0.,1)-stem(LEAVES[1][0]))*[.10,.23,.13],[.25,.78,.34],3,.56,stem(LEAVES[1][0])),
            (corolla(.79,5.25),corolla(.79,5.25,.035),[.48,.19,.72],0,.79,BASE)]):
            p=np.asarray(p)+[0,0,.035]; add(p[None,:],np.asarray(b)[None,:],c,.72,.061 if i!=1 else .105,0,g,prog,pivot)
        self.p=np.concatenate(pts).astype(np.float32); self.bud=np.concatenate(buds).astype(np.float32)
        self.color=np.concatenate(cols).astype(np.float32); self.lum=np.concatenate(lums).astype(np.float32)
        self.size=np.concatenate(sizes).astype(np.float32); self.angle=np.concatenate(angles).astype(np.float32)
        self.group=np.concatenate(groups); self.progress=np.concatenate(progress).astype(np.float32); self.pivot=np.concatenate(pivots).astype(np.float32)
        self.phrase=rng.integers(0,3,len(self.p)); self.phrase[-3:]=np.arange(3)
        assert len(self.p)==COUNT, len(self.p)
        self.phase=rng.uniform(0,TAU,COUNT).astype(np.float32)
        self.phase2=rng.uniform(0,TAU,COUNT).astype(np.float32)
        # A directed wave: stem -> calyx -> bud -> flaring petal -> leaves.
        g=self.group; u=self.progress
        self.delay=np.select([g==1,g==CALYX,g==0,(g>=2)&(g<CALYX)],[.10+5.0*u,5.0+.85*u,5.65+2.55*u,1.05+.65*(g-2)+1.55*u]).astype(np.float32)
        self.delay+=rng.uniform(0,.46,COUNT).astype(np.float32)
        self.travel=rng.uniform(.9,1.85,COUNT).astype(np.float32)
        # Text approaches from near the growing branch, in broad curving streams.
        sign=rng.choice([-1.,1.],COUNT); spread=rng.uniform(.9,4.0,COUNT)
        self.start=self.bud.copy(); self.start[:,0]+=sign*spread
        self.start[:,1]-=rng.uniform(.15,2.7,COUNT); self.start[:,2]+=rng.uniform(-1.6,2.1,COUNT)
        self.start=np.asarray(self.start,np.float32); self.sign=sign.astype(np.float32)
        self.petal_mask=g==0; self.leaf_mask=(g>=2)&(g<CALYX)
        self.bend=np.clip((self.p[:,1]-stem(1)[1])/(STEM_LENGTH+1.5),0,1.25).astype(np.float32)
        self.wind_weight=(.010+.023*np.where(self.petal_mask,u**2,np.where(self.leaf_mask,u,0))).astype(np.float32)

    def state(self,t):
        # Complete the local word assembly before opening the bud.
        a=smooth((t-self.delay)/self.travel)
        opening=smooth((t-8.5)/4.6)
        unfold=smooth((t-self.delay+.15)/2.0)
        blend=np.where(self.petal_mask,opening,np.where(self.leaf_mask,unfold,1.0))
        target=mix(self.bud,self.p,blend[:,None])
        p=mix(self.start,target,a[:,None])
        arc=np.sin(np.pi*a)
        p[:,0]+=arc*self.sign*.34*np.sin(self.phase+t*.92)
        p[:,1]+=arc*(.50+.27*np.cos(self.phase+t*.92))
        p[:,2]+=arc*.43*np.sin(self.phase2+t*.8)
        # Wind: coherent rooted stem bend plus travelling ripples over petals/leaves.
        # Each phrase also drifts a little independently, even during macro shots.
        b=np.clip((p[:,1]-stem(1)[1])/(STEM_LENGTH+1.5),0,1.3)
        wind=.115*np.sin(t*.92-.58*b)+.036*np.sin(t*1.52+.5-1.6*b)
        p[:,0]+=a*wind*b**1.8
        p[:,2]+=a*(.065*np.sin(t*.76-.7*b)+.022*np.sin(t*1.5-b))*b**1.7
        local=np.where(self.petal_mask,self.progress**1.6,np.where(self.leaf_mask,self.progress**1.4,0.))
        wave=np.sin(t*1.25+2.2*self.p[:,0]-1.1*self.p[:,1])
        p[:,1]+=a*.038*local*wave
        p[:,2]+=a*.060*local*np.sin(t*1.14+2.1*self.p[:,0]+.8*self.p[:,1])
        p[:,0]+=a*self.wind_weight*np.sin(t*.99+self.phase)
        p[:,1]+=a*self.wind_weight*.58*np.cos(t*1.13+self.phase2)
        p[:,2]+=a*self.wind_weight*.36*np.sin(t*.87+self.phase2)
        opacity=smooth((t-self.delay)/.43)
        shimmer=.94+.06*np.sin(self.phase+t*1.45)
        # Keep the world-space plant fixed during the final orbital shot.
        settle=float(smooth((t-BUILD_END)/1.1))
        p=mix(p,self.p,settle)
        # The rooted end disappears into the garden floor, never a floating cut.
        opacity*=smooth((p[:,1]+6.45)/.42)
        return p.astype(np.float32), opacity*shimmer


def cinema_curve(t, times, values):
    """Shape-preserving cubic Hermite interpolation; continuous velocity."""
    times=np.asarray(times,dtype=np.float64)
    values=np.asarray(values,dtype=np.float64)
    slopes=np.diff(values,axis=0)/np.diff(times).reshape((-1,)+(1,)*(values.ndim-1))
    tangents=np.zeros_like(values)
    left,right=slopes[:-1],slopes[1:]
    same=left*right>0
    tangents[1:-1]=np.where(same,2*left*right/np.where(same,left+right,1),0)
    i=int(np.clip(np.searchsorted(times,t)-1,0,len(times)-2))
    dt=times[i+1]-times[i]; u=np.clip((t-times[i])/dt,0,1)
    return ((2*u**3-3*u*u+1)*values[i]+(u**3-2*u*u+u)*dt*tangents[i]
            +(-2*u**3+3*u*u)*values[i+1]+(u**3-u*u)*dt*tangents[i+1])


def close_camera(flower,t,points,aspect=1.):
    full=max(10.1,11.8*min(1.,aspect))
    home=np.array([.12,-.60,.10],np.float32)
    if t < FIRST_TOUR:
        times=[0,1.5,3.8,5.9,7.7,9.2,FIRST_TOUR]
        targets=np.array([stem(.84)+[0,.18,0],stem(.73)+[0,.20,0],
            stem(.49)+[0,.18,0],stem(.14)+[0,.15,0],
            [.20,1.12,.45],[.26,2.25,.40],home],dtype=np.float32)
        dists=[2.45,2.50,2.68,2.72,3.05,3.80,full]
        target=cinema_curve(t,times,targets).astype(np.float32)
        far=math.exp(float(cinema_curve(t,times,np.log(dists))))
        az=float(cinema_curve(t,times,[-.12,-.09,.025,.11,.14,.12,0]))
        el=float(cinema_curve(t,times,[.035,.035,.065,.09,.13,.12,.045]))
        hero=-1; macro=0.
    elif t < ORBIT_START:
        hero=min(2,int((t-FIRST_TOUR)/PART))
        local=t-FIRST_TOUR-hero*PART
        macro=float(smooth(local/2.5)*(1-smooth((local-5.0)/3.0)))
        anchor=flower.p[-3+hero]
        focus=anchor+.65*(points[-3+hero]-anchor)
        target=mix(home,focus,macro).astype(np.float32)
        far=math.exp(float(mix(math.log(full),math.log(.57),macro)))
        az=macro*[.06,.12,-.05][hero]; el=mix(.045,.075,macro)
    else:
        hero=-1; macro=0.; target=home.copy(); far=full
        elapsed=t-ORBIT_START
        ramp=3.0
        travel=elapsed**2/(2*ramp) if elapsed<ramp else elapsed-ramp/2
        az=TAU*travel/ORBIT_PERIOD
        el=.045+.13*(1-math.cos(az))
    direction=unit([math.sin(az),el,math.cos(az)])
    return target+direction*far,target,hero,macro


def camera(flower,t,points,aspect=1.):
    # Cinematic descent inspired by Her Garden; all plants are stationary.
    if t<INTRO:
        end,look,_,_=close_camera(flower,0,points,aspect)
        u=float(smooth(t/INTRO)); k=1-u
        a=1.30*k*k
        eye=end+np.array([math.sin(a)*31*k,19*k,math.cos(a)*31*k],np.float32)
        target=mix(np.array([0,-3.3,0],np.float32),look,u)
        return eye,target,-1,0.
    eye,target,hero,macro=close_camera(flower,t-INTRO,points,aspect)
    if t>=FINALE:
        eye,target,_,_=close_camera(flower,FINALE-INTRO,points,aspect)
        q=float(smooth((t-FINALE)/3.3))
        target=target+np.array([0,2.4*q,0],np.float32)
    return eye,target,hero,macro


def night_amount(t):
    return float(smooth((t-5.0)/13.0))


# A procedural celestial sphere, anchored to world directions. No photographs
# or external assets are needed; stars and nebula stay fixed during the orbit.
class Galaxy:
    def __init__(self):
        rng=np.random.default_rng(90721)
        W,H=3072,1536
        self.W,self.H=W,H
        def noise(w,h):
            v=rng.random((h,w),dtype=np.float32)
            # Periodic longitude: include wrapped margins before interpolation.
            v=np.pad(v,((2,2),(2,2)),mode='wrap')
            mx,my=np.meshgrid(np.arange(W,dtype=np.float32)*w/W+1.5,
                              np.linspace(2,h+1,H,dtype=np.float32))
            return np.clip(cv2.remap(v,mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP),0,1)
        broad=noise(12,7); medium=noise(43,22); fine=noise(170,85)
        lon=np.linspace(-np.pi,np.pi,W,endpoint=False,dtype=np.float32)[None,:]
        lat=np.linspace(np.pi/2,-np.pi/2,H,dtype=np.float32)[:,None]
        # A tilted galactic plane plus fine, broken dust lanes.
        plane=np.arcsin(np.clip(np.sin(lat)*.88+np.cos(lat)*.475*np.sin(lon+.65),-1,1))
        band=np.exp(-(plane/.25)**2)
        wisps=np.maximum(0,(.43*broad+.37*medium+.20*fine)-.28)
        cloud=band*(wisps**1.25)*2.9
        dust=np.exp(-((plane-.065*(medium-.5))/.045)**2)*(.25+.55*fine)
        cloud*=1-.62*dust
        violet=np.clip(.45+.8*(broad-.5)+.22*np.sin(lon*2+.4),0,1)
        sky=np.empty((H,W,3),np.float32)
        sky[:]=[.009,.013,.034]
        sky+=broad[...,None]*np.array([.017,.020,.038],np.float32)
        sky+=cloud[...,None]*np.stack([.12+.27*violet,.16-.06*violet,.32+.14*violet],-1)
        # Stars of different color and magnitude, with a tiny number of soft halos.
        stars=np.zeros_like(sky)
        n=10500
        xs=rng.integers(0,W,n); ys=rng.integers(1,H-1,n)
        val=.09+.82*rng.power(.48,n)
        hue=rng.uniform(0,1,n)
        for x,y,v,c in zip(xs,ys,val,hue):
            rgb=(float(v*(.80+.20*c)),float(v*(.89+.10*c)),float(v*(1-.12*c)))
            stars[y,x]=np.maximum(stars[y,x],rgb)
            if v>.79: cv2.circle(stars,(int(x),int(y)),1,tuple(float(k*.64) for k in rgb),-1); stars[y,x]=rgb
        sky+=stars*.83+cv2.GaussianBlur(stars,(0,0),2.0)*.43
        self.texture=np.clip(sky,0,1).astype(np.float32)

    def render(self,forward,right,up,rx,ry):
        x=forward[0]+rx*right[0]+ry*up[0]
        y=forward[1]+rx*right[1]+ry*up[1]
        z=forward[2]+rx*right[2]+ry*up[2]
        lon=np.arctan2(x,z); lat=np.arctan2(y,np.hypot(x,z))
        u=((lon+np.pi)*(self.W/(2*np.pi))).astype(np.float32)%self.W
        v=((np.pi/2-lat)*((self.H-1)/np.pi)).astype(np.float32)
        return cv2.remap(self.texture,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)


class Garden:
    GROUND=-6.40
    def __init__(self,w,h,flower):
        # Full-resolution text raster, coarse depth field only for occlusion.
        self.w,self.h=w,h; self.scale_x=self.scale_y=1.
        self.flower=flower; self.galaxy=Galaxy()
        rng=np.random.default_rng(20261223)
        self.instances=[]
        # World-space grass tufts distributed on the meadow; camera parallax is real.
        n=22000
        a=rng.uniform(0,TAU,n); r=30*np.sqrt(rng.random(n))
        self.grass=np.stack((r*np.cos(a),np.full(n,self.GROUND),r*np.sin(a)),axis=1).astype(np.float32)
        self.grass_h=rng.uniform(.09,.55,n).astype(np.float32)
        self.grass_bend=rng.uniform(-.22,.22,(n,2)).astype(np.float32)
        self.grass_tint=rng.integers(0,4,n)
        self.fly=rng.uniform([-17,-4.8,-17],[17,4.0,17],(360,3)).astype(np.float32)
        self.fly_phase=rng.uniform(0,TAU,360).astype(np.float32)
        for ring,count in [(3.1,7),(5.4,12),(7.8,18),(11.5,30),(16.,42),(22.,55),(29.,68)]:
            phase=rng.uniform(0,TAU)
            for i in range(count):
                a=phase+TAU*(i+rng.uniform(-.26,.26))/count; r=ring+rng.uniform(-1.25,1.25)
                x,z=r*math.cos(a),r*math.sin(a)
                sc=rng.uniform(.35,.52) if ring<8 else rng.uniform(.48,.83)
                theta=rng.uniform(0,TAU); co,si=math.cos(theta),math.sin(theta)
                rot=np.array([[co,0,si],[0,1,0],[-si,0,co]],np.float32)
                plant=np.array([x,self.GROUND+STEM_LENGTH*sc+.12*sc,z],np.float32)
                self.instances.append((sc,rot,plant,float(rng.uniform(.80,1.05))))
        # Exact same geometry, phrase IDs, glyph sizes and veins as the purple plant.
        # Each instance contains all 22,000 glyphs; only distant sub-pixel glyphs
        # are decimated for rendering, with intensity compensation.
        self.order=rng.permutation(COUNT)
        self.p=flower.p[self.order]; self.sizes=flower.size[self.order]
        self.phrase=flower.phrase[self.order]; self.angles=flower.angle[self.order]
        self.group=flower.group[self.order]; self.lum=flower.lum[self.order]
        self.color=flower.color[self.order].copy()
        pet=self.group==0
        # White spathe and spike; green text stems and leaves, as on a white calla.
        self.color[pet]=[.91,.94,1.]
        self.color[~pet]*=.92
        self.color[self.group==0]=[.94,.96,1.]
        self.xx,self.yy=np.meshgrid(np.arange(w,dtype=np.float32)+.5,np.arange(h,dtype=np.float32)+.5)

    def render(self,eye,target,focal,macro,renderer,t):
        w,h=self.w,self.h; f=focal
        forward=unit(target-eye); right=unit(np.cross(forward,[0,1,0])); up=unit(np.cross(right,forward))
        rx=(self.xx-w*.5)/f; ry=(h*.5-self.yy)/f
        ray_y=forward[1]+rx*right[1]+ry*up[1]
        ground=np.where(ray_y<-.0001,(self.GROUND-eye[1])/np.minimum(ray_y,-.0001),1e5).astype(np.float32)
        ground=np.where(ground>.12,ground,1e5).astype(np.float32)
        sky=self.galaxy.render(forward,right,up,rx,ry)
        night=night_amount(t)
        # Warm dusk turns into a deep blue/purple Milky Way with a world-fixed moon.
        ray_x=forward[0]+rx*right[0]+ry*up[0]
        ray_z=forward[2]+rx*right[2]+ry*up[2]
        ray_norm=np.sqrt(ray_x*ray_x+ray_y*ray_y+ray_z*ray_z)
        elev=ray_y/ray_norm
        horizon=np.exp(-np.abs(elev)*4.7)
        sun=unit([-.42,.08,-.90]); moon=unit([.34,.40,-.85])
        dot=(ray_x*sun[0]+ray_y*sun[1]+ray_z*sun[2])/ray_norm
        dusk=np.empty_like(sky); dusk[:]=[.070,.085,.19]
        dusk+=horizon[...,None]*np.array([.30,.13,.06],np.float32)
        dusk+=np.exp(-np.maximum(0,1-dot)*8)[...,None]*np.array([.30,.12,.028],np.float32)
        dusk+=np.exp(-np.maximum(0,1-dot)*1400)[...,None]*np.array([.85,.54,.27],np.float32)
        sky=mix(dusk,sky,night)
        md=(ray_x*moon[0]+ray_y*moon[1]+ray_z*moon[2])/ray_norm
        moon_disc=smooth((md-.99935)/.00012)
        moon_halo=np.exp(-np.maximum(0,1-md)*200)
        sky+=night*(moon_halo[...,None]*np.array([.055,.075,.14],np.float32)+moon_disc[...,None]*np.array([.66,.72,.83],np.float32))
        # Perspective-correct ground texture, anchored to the garden rather than screen.
        gx=eye[0]+ray_x*np.minimum(ground,100); gz=eye[2]+ray_z*np.minimum(ground,100)
        grassnoise=.5+.22*np.sin(gx*1.1+gz*.65)+.13*np.cos(gz*2.7-gx*.9)+.10*np.sin(gx*8.3+gz*5.2)
        land=np.empty_like(sky); land[:]=mix(np.array([.075,.115,.051]),np.array([.009,.025,.018]),night)
        land+=grassnoise[...,None]*mix(np.array([.055,.095,.028]),np.array([.013,.037,.021]),night)
        fog=smooth((ground-15)/48)*.65
        land=mix(land,mix(np.array([.23,.14,.12]),np.array([.025,.028,.065]),night),fog[...,None])
        sky=mix(sky,land,(smooth((75-ground)/24))[...,None])
        # Thin grass blades projected into the same camera as the text flowers.
        basis=np.stack([right,up,forward],axis=1)
        gp=(self.grass-eye)@basis; gd=gp[:,2]
        fac=f/np.maximum(gd,.2)
        xx=w*.5+gp[:,0]*fac; yy=h*.5-gp[:,1]*fac
        gv=(gd>.30)&(gd<40)&(xx>-40)&(xx<w+40)&(yy>0)&(yy<h+100)&(self.grass_h*fac>2)
        ids=np.flatnonzero(gv)
        if len(ids):
            end=self.grass[ids].copy(); end[:,1]+=self.grass_h[ids]
            end[:,0]+=self.grass_bend[ids,0]+.055*np.sin(t*1.4+self.grass[ids,0])
            end[:,2]+=self.grass_bend[ids,1]
            ep=(end-eye)@basis; ef=f/np.maximum(ep[:,2],.2)
            ex=w*.5+ep[:,0]*ef; ey=h*.5-ep[:,1]*ef
            lines=np.stack((np.stack((xx[ids],yy[ids]),1),np.stack((ex,ey),1)),1).astype(np.int32)
            for k in range(4):
                cc=mix(np.array([.10,.17,.069]),np.array([.017,.058,.032]),night)*(0.72+k*.23)
                sel=lines[self.grass_tint[ids]==k]
                if len(sel): cv2.polylines(sky,sel,False,tuple(float(v) for v in cc),1,cv2.LINE_8)
        # A few drifting, softly glowing fireflies at night (world space).
        if night>.02:
            fp=self.fly.copy(); ph=self.fly_phase
            fp[:,0]+=.45*np.sin(t*.6+ph); fp[:,1]+=.22*np.cos(t*.8+ph); fp[:,2]+=.5*np.cos(t*.5+ph)
            pp=(fp-eye)@basis; fd=pp[:,2]; ff=f/np.maximum(fd,.2)
            fx=(w*.5+pp[:,0]*ff).astype(int); fy=(h*.5-pp[:,1]*ff).astype(int)
            valid=(fd>.5)&(fx>=0)&(fx<w)&(fy>=0)&(fy<h)
            for i in np.flatnonzero(valid):
                v=night*(.25+.75*(.5+.5*math.sin(t*2+float(ph[i])))**2)
                cv2.circle(sky,(int(fx[i]),int(fy[i])),max(1,min(3,int(ff[i]*.018))),(.85*v,.75*v,.35*v),-1)
        xs=[]; ys=[]; ds=[]; ws=[]; ps=[]; angles=[]; rgbs=[]
        basis=np.stack([right,up,forward],axis=1)
        for sc,rot,plant,tint in self.instances:
            center=(plant+np.array([0,-1.7*sc,0],np.float32)-eye)@basis
            radius=5.9*sc
            if center[2]+radius<.15: continue
            if abs(center[0])>max(center[2],0)*w/(2*f)+radius*1.5: continue
            if abs(center[1])>max(center[2],0)*h/(2*f)+radius*1.5: continue
            projected=sc*f/max(.6,float(center[2]))
            # Preserve the full text texture on any nearby flower.
            fraction=float(np.clip((projected/105)**1.35,.055,1))
            n=min(COUNT,max(950,int(COUNT*fraction)))
            camera_p=self.p[:n]@(rot.T@basis)*sc+(plant-eye)@basis
            d=camera_p[:,2]; factor=f/np.maximum(d,.12)
            x=w*.5+camera_p[:,0]*factor; y=h*.5-camera_p[:,1]*factor
            width=self.sizes[:n]*sc*factor
            v=(d>.22)&(x>-width)&(x<w+width)&(y>-width)&(y<h+width)&(width< w*.22)
            if not np.any(v): continue
            ix=np.flatnonzero(v); d=d[ix]; width=width[ix]
            opacity=np.minimum(1.,width/2.)**1.4
            rooted=smooth((self.p[ix,1]+6.45)/.42)
            fog=np.clip(1.05-.021*(d-5),.30,1.)
            # Sub-pixel words remain dim; distant plants are still made of glyphs.
            boost=min(2.4,1/math.sqrt(fraction))
            rgb=self.color[ix]*(self.lum[ix]*opacity*rooted*fog*tint*boost*np.where(self.group[ix]==0,1.95,1.12))[:,None]
            xs.append(x[ix]); ys.append(y[ix]); ds.append(d); ws.append(np.maximum(2,width)); ps.append(self.phrase[ix]); angles.append(self.angles[ix]); rgbs.append(rgb)
        if not xs: return sky,ground
        x,y,d,width,phrase,ang,rgb=map(np.concatenate,(xs,ys,ds,ws,ps,angles,rgbs))
        # Coarse depth from actual glyph positions, not an opaque petal overlay.
        cell=4; gw=(w+cell-1)//cell; gh=(h+cell-1)//cell
        gx=np.clip((x/cell).astype(int),0,gw-1); gy=np.clip((y/cell).astype(int),0,gh-1)
        field=np.full((gh,gw),1e5,np.float32); np.minimum.at(field,(gy,gx),d)
        field=cv2.erode(field,np.ones((3,3),np.uint8))
        near=field[gy,gx]; rgb*=(1-.92*smooth((d-near-.16)/.65))[:,None]
        renderer.buffer.fill(0)
        renderer.draw_words(x,y,width,phrase,ang,rgb.astype(np.float32))
        light=renderer.buffer.reshape(h,w,3)
        image=1-np.exp(-light*1.22)
        # Soft contact contrast makes the white strokes readable over the nebula.
        occupancy=cv2.GaussianBlur(np.max(light,axis=2),(0,0),1.6)
        matte=1-np.exp(-occupancy*2.7)
        sky*=1-.70*matte[...,None]
        im=np.clip(image+sky*(1-image),0,1)
        depth=cv2.resize(field,(w,h),interpolation=cv2.INTER_NEAREST)
        return im,np.minimum(depth,ground)


class Renderer:
    def __init__(self,w,h,font):
        self.w,self.h=w,h
        self.focal=min(w,h)*1.24
        self.flower=Flower(); self.sprites=Sprites(font)
        self.buffer=np.zeros((h*w,3),np.float32)
        self.garden=Garden(w,h,self.flower)

    def project(self,p,eye,target):
        forward=unit(target-eye); right=unit(np.cross(forward,[0,1,0])); up=unit(np.cross(right,forward))
        rel=p-eye
        depth=rel[:,0]*forward[0]+rel[:,1]*forward[1]+rel[:,2]*forward[2]
        factor=self.focal/np.maximum(depth,.04)
        rx=rel[:,0]*right[0]+rel[:,1]*right[1]+rel[:,2]*right[2]
        ry=rel[:,0]*up[0]+rel[:,1]*up[1]+rel[:,2]*up[2]
        return self.w*.5+rx*factor, self.h*.5-ry*factor, depth,factor

    def stamp(self,x,y,width,phrase,angle,rgb):
        # Vectorized, additive, sparse glyph rasterization; no 15k draw calls.
        if not len(x): return
        dx,dy,a,sw,sh=self.sprites.mask(phrase,width,angle)
        if not len(a): return
        h,w=self.h,self.w
        if fast_stamp is not None:
            fast_stamp(self.buffer,x.astype(np.float32,copy=False),y.astype(np.float32,copy=False),dx,dy,a,rgb,w,h)
            return
        # Chunk close-up glyphs to bound temporary memory.
        chunk=max(1, min(2048, 240000//len(a)))
        for j in range(0,len(x),chunk):
            sl=slice(j,j+chunk)
            xf=x[sl,None]; yf=y[sl,None]
            xi=np.floor(xf).astype(np.int32); yi=np.floor(yf).astype(np.int32)
            fx=xf-xi; fy=yf-yi
            for ox,oy,weight in ((0,0,(1-fx)*(1-fy)),(1,0,fx*(1-fy)),(0,1,(1-fx)*fy),(1,1,fx*fy)):
                xx=xi+dx+ox; yy=yi+dy+oy
                valid=(xx>=0)&(xx<w)&(yy>=0)&(yy<h)
                dest=(yy*w+xx)[valid]
                vals=(rgb[sl,None,:]*a[None,:,None]*weight[:,:,None])[valid]
                np.add.at(self.buffer,dest,vals)

    def draw_words(self,x,y,width,phrase,angle,rgb):
        if not len(x): return
        sizes=self.sprites.SIZES
        bins=np.clip(np.searchsorted(sizes,width),0,len(sizes)-1)
        lo=np.maximum(0,bins-1)
        bins=np.where(abs(sizes[lo]-width)<abs(sizes[bins]-width),lo,bins)
        angles=np.clip(np.rint(angle/15)*15,-30,30).astype(np.int32)
        angles[sizes[bins]<9]=0
        keys=bins*15+phrase*5+(angles//15+2)
        order=np.argsort(keys); keys=keys[order]
        cuts=np.r_[0,np.flatnonzero(np.diff(keys))+1,len(keys)]
        for i,j in zip(cuts[:-1],cuts[1:]):
            k=int(keys[i]); ix=order[i:j]
            self.stamp(x[ix],y[ix],int(sizes[k//15]),(k%15)//5,(k%5-2)*15,rgb[ix])

    def render(self,t):
        f=self.flower; w,h=self.w,self.h
        local=max(0.,t-INTRO)
        p,alpha=f.state(local)
        if t<INTRO: alpha*=0.
        eye,target,hero,z=camera(f,t,p,w/h)
        x,y,depth,scale=self.project(p,eye,target)
        garden,gdepth=self.garden.render(eye,target,self.focal,z if local>=FIRST_TOUR else .45,self,t)
        # World-space occlusion after assembly: flowers in front hide the rooted end.
        gx=np.clip((x*self.garden.scale_x).astype(int),0,self.garden.w-1)
        gy=np.clip((y*self.garden.scale_y).astype(int),0,self.garden.h-1)
        foreground=(gdepth[gy,gx]<depth-.12)
        foreground_weight=float(smooth((local-BUILD_END)/1.2))*(1-float(smooth(z/.5)))
        alpha=alpha*(1-foreground_weight*foreground.astype(np.float32))
        flight=np.sin(np.pi*smooth((local-f.delay)/f.travel))
        widths=f.size*scale*(1+1.50*flight)
        # A near-plane phrase should not turn into a giant blurry billboard.
        # Keep the regular word texture crisp and make macro rendering bounded.
        alpha*=1-.88*smooth((widths-w*.22)/(w*.25))
        widths=np.minimum(widths,w*.31)
        # The three featured phrases have ordinary sizes in world space.
        # Only the currently featured phrase is enlarged, and only while close.
        if hero>=0:
            ix=COUNT-3+hero
            emphasis=float(smooth((z-.38)/.62))
            widths[ix]=mix(widths[ix],.275*scale[ix],emphasis)
        visible=(depth>.045)&(alpha>.012)&(x> -widths)&(x<w+widths)&(y> -widths*.6)&(y<h+widths*.6)
        rgb=f.color*(f.lum*alpha*(1+.65*flight)*np.where(f.group==0,1.95,1.42))[:,None]
        # Subtle depth attenuation, so far-side lettering doesn't overwhelm the rim.
        rgb*=np.clip(1.1-.045*(depth-6),.54,1.22)[:,None]
        # Word-based depth field: the near wall of the cup screens the far
        # wall, while the actual open mouth still exposes the inner spike.
        # Never draw an opaque polygon or a photographic overlay.
        if z<.92:
            cell=5
            gw,gh=max(1,(w+cell-1)//cell),max(1,(h+cell-1)//cell)
            valid=visible[:f.petal_count] & (alpha[:f.petal_count]>.55)
            ii=np.flatnonzero(valid)
            px=np.clip((x[ii]/cell).astype(int),0,gw-1)
            py=np.clip((y[ii]/cell).astype(int),0,gh-1)
            field=np.full((gh,gw),1e5,np.float32)
            np.minimum.at(field,(py,px),depth[ii])
            field=cv2.erode(field,np.ones((3,3),np.uint8))
            gx=np.clip((x/cell).astype(int),0,gw-1)
            gy=np.clip((y/cell).astype(int),0,gh-1)
            delta=depth-field[gy,gx]
            screen=smooth((delta-.17)/.54)*(1-smooth(z/.92))
            rgb*= (1-.88*screen)[:,None]
        focus=hero>=0 and z>.55
        if focus:
            # Preserve the surrounding texture but open a readable pocket around the target.
            strength=float(smooth((z-.55)/.45))
            dist=((x-w*.5)/(w*.36))**2+((y-h*.5)/(h*.15))**2
            rgb*= (1-strength*.91*np.exp(-dist*1.35))[:,None]
            rgb*= (1-strength*.29)
            rgb*= (1-.65*strength*smooth((depth-.72)/1.5))[:,None]
            # The target is drawn last with high contrast; it remains part of the geometry.
            visible[COUNT-3+hero]=False
        inds=np.flatnonzero(visible)
        self.buffer.fill(0)
        if len(inds):
            self.draw_words(x[inds],y[inds],widths[inds],f.phrase[inds],f.angle[inds],rgb[inds])
        if focus:
            ix=COUNT-3+hero
            width=int(np.clip(round(widths[ix]),4,int(w*.74)))
            bright=mix(rgb[ix]/max(1-strength*.29,.01),mix(f.color[ix]*1.3,np.array([.94,.83,1.]) if hero!=1 else np.array([.73,1.,.77]),.7)*1.75,strength)
            self.stamp(np.array([x[ix]]),np.array([y[ix]]),width,hero,int(3*np.sin(t*1.05+f.phase[ix])),bright[None,:].astype(np.float32))
        light=self.buffer.reshape(h,w,3)
        # Two-scale bloom, computed from the actual text pixels only.
        small=cv2.resize(light,(max(1,w//4),max(1,h//4)),interpolation=cv2.INTER_AREA)
        soft=cv2.GaussianBlur(small,(0,0),1.25)
        wide=cv2.GaussianBlur(small,(0,0),4.4)
        glow=cv2.resize(soft,(w,h),interpolation=cv2.INTER_LINEAR)*.13+cv2.resize(wide,(w,h),interpolation=cv2.INTER_LINEAR)*.15
        exposed=light*1.38+glow
        image=1-np.exp(-exposed)
        # Every flower is formed exclusively from text glyphs.
        # Preserve dark purple letter contrast even against white garden flowers.
        # The halo is derived only from actual rendered glyph pixels.
        bg=garden
        occupancy=cv2.GaussianBlur(np.max(light,axis=2),(0,0),max(2.,w/210.))
        matte=1-np.exp(-occupancy*8.)
        # Use a soft depth-aware silhouette, derived from visible text locations,
        # so the background never washes out the luminous Persian strokes.
        gh,gw=max(1,h//3),max(1,w//3)
        gx=np.clip((x*gw/w).astype(int),0,gw-1)
        gy=np.clip((y*gh/h).astype(int),0,gh-1)
        silhouette=np.zeros((gh,gw),np.uint8)
        ii=np.flatnonzero(visible & (alpha>.15))
        silhouette[gy[ii],gx[ii]]=255
        kernel=max(5,int(gw/60)|1)
        silhouette=cv2.dilate(silhouette,np.ones((kernel,kernel),np.uint8))
        silhouette=cv2.morphologyEx(silhouette,cv2.MORPH_CLOSE,np.ones((kernel,kernel),np.uint8))
        silhouette=cv2.GaussianBlur(silhouette.astype(np.float32)/255,(0,0),max(1.,gw/280.))
        silhouette=cv2.resize(silhouette,(w,h),interpolation=cv2.INTER_LINEAR)
        matte=np.maximum(matte,silhouette)
        bg*= (1-.84*matte[...,None])*(1-.63*z)*.89
        image=np.clip(image+bg*(1-image),0,1)
        # Finale: fireflies converge into the exact third Persian phrase in the sky.
        if t>FINALE+.5:
            self.finale_fireflies(image,t)
        return cv2.cvtColor((np.clip(image,0,1)*255).astype(np.uint8),cv2.COLOR_RGB2BGR)

    def finale_fireflies(self,image,t):
        w,h=self.w,self.h
        if not hasattr(self,'finale_xy'):
            rng=np.random.default_rng(42)
            mask=np.asarray(self.sprites.images[2].resize((520,104),Image.Resampling.LANCZOS))
            yy,xx=np.nonzero(mask>140)
            ii=rng.choice(len(xx),min(1250,len(xx)),replace=False)
            self.finale_xy=np.stack((xx[ii]/520-.5,yy[ii]/104-.5),1)
            self.finale_start=rng.uniform([.06,.04],[.94,.40],(len(ii),2))
            self.finale_phase=rng.uniform(0,TAU,len(ii))
        a=float(smooth((t-FINALE-.5)/3.0)); fade=float(smooth((t-FINALE-.5)/1.1))
        target=self.finale_xy*np.array([.70,.70*w/h/5])+[.5,.115]
        p=mix(self.finale_start,target,a)
        p[:,0]+=(1-a)*.024*np.sin(t*1.8+self.finale_phase)
        p[:,1]+=(1-a)*.014*np.cos(t*2+self.finale_phase)
        layer=np.zeros((h,w,3),np.float32)
        for (x,y),ph in zip(p,self.finale_phase):
            v=fade*(.77+.23*math.sin(t*2+ph))
            cv2.circle(layer,(int(x*w),int(y*h)),max(1,round(w/800)),(.98*v,.87*v,.54*v),-1)
        image[:]=np.clip(image+layer+cv2.GaussianBlur(layer,(0,0),3)*.65,0,1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--width',type=int,default=1080)
    p.add_argument('--height',type=int,default=1920)
    p.add_argument('--font',default=None)
    p.add_argument('--fps',type=int,default=30,help='target live FPS / exact exported video FPS')
    p.add_argument('--show-fps',action='store_true',help='show measured live FPS in the window')
    p.add_argument('--still',type=float,default=None,help='render the indicated second, without a window')
    p.add_argument('--output',default='flower.png')
    p.add_argument('--video',default=None,help='render an MP4 to this path instead of opening a window')
    p.add_argument('--seconds',type=float,default=DURATION)
    p.add_argument('--ss',type=int,choices=[1,2],default=1,help='2 = supersampling for cleaner text (slower)')
    p.add_argument('--crf',type=int,default=17,help='H.264 quality with FFmpeg (lower is better)')
    p.add_argument('--start',type=float,default=0.)
    args=p.parse_args()
    if min(args.width,args.height)<320 or args.fps<1 or args.seconds<=0: p.error('invalid dimensions, fps or duration')
    renderer=Renderer(args.width*args.ss,args.height*args.ss,font_path(args.font) if features.check('raqm') else None)
    def frame_at(t):
        im=renderer.render(t)
        return cv2.resize(im,(args.width,args.height),interpolation=cv2.INTER_AREA) if args.ss>1 else im
    if args.still is not None:
        if not cv2.imwrite(args.output,frame_at(args.still)): raise OSError(args.output)
        print('Saved:',args.output); return
    if args.video:
        ffmpeg=shutil.which('ffmpeg')
        if not ffmpeg:
            try:
                import imageio_ffmpeg
                ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
            except ImportError:
                pass
        if ffmpeg and args.width%2==0 and args.height%2==0:
            encoder=subprocess.Popen([ffmpeg,'-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24',
                '-s',f'{args.width}x{args.height}','-r',str(args.fps),'-i','-', '-an','-c:v','libx264',
                '-preset','fast','-crf',str(args.crf),'-maxrate','7M','-bufsize','14M',
                '-pix_fmt','yuv420p','-profile:v','high','-level:v','4.1','-movflags','+faststart',args.video],stdin=subprocess.PIPE)
            try:
                for i in range(math.ceil(args.seconds*args.fps)):
                    encoder.stdin.write(frame_at(args.start+i/args.fps).tobytes())
                    if i%args.fps==0: print(f'{i/args.fps:.0f}/{args.seconds:g} s',flush=True)
            finally:
                encoder.stdin.close(); code=encoder.wait()
            if code: raise RuntimeError(f'FFmpeg exited {code}')
        else:
            raise RuntimeError('Web export requires FFmpeg and even dimensions. Install imageio-ffmpeg.')
        return
    name='For Khale Yasi | Her Garden | 22,000 phrases per flower'
    cv2.namedWindow(name,cv2.WINDOW_NORMAL)
    cv2.resizeWindow(name,args.width,args.height)
    for preview_t in (2.,8.,17.,25.,33.,40.):  # warm glyph cache and optional JIT
        renderer.render(preview_t)
    clock=time.perf_counter(); offset=args.start; paused=False; frozen=offset; fullscreen=False
    print('ESC/Q: quit | SPACE: pause | R: restart | F: fullscreen | S: save frame')
    measured=0.; prev_frame=None
    try:
        while True:
            frame_start=time.perf_counter()
            t=frozen if paused else (offset+frame_start-clock)%DURATION
            frame=frame_at(t)
            if prev_frame is not None:
                instantaneous=1/max(frame_start-prev_frame,1e-6)
                measured=instantaneous if measured==0 else .9*measured+.1*instantaneous
            prev_frame=frame_start
            if args.show_fps: cv2.putText(frame,f"{measured:.1f} / {args.fps} FPS",(12,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(200,210,220),1,cv2.LINE_AA)
            cv2.imshow(name,frame)
            key=cv2.waitKey(max(1,round(1000/args.fps-(time.perf_counter()-frame_start)*1000)))&255
            if key in (27,ord('q')): break
            if key==ord(' '):
                if paused: offset=frozen; clock=time.perf_counter(); paused=False
                else: frozen=t; paused=True
            if key==ord('r'): offset=0.; clock=time.perf_counter(); frozen=0.; paused=False
            if key==ord('s'): cv2.imwrite('yasi_flower_snapshot.png',frame)
            if key==ord('f'):
                fullscreen=not fullscreen
                cv2.setWindowProperty(name,cv2.WND_PROP_FULLSCREEN,cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            if cv2.getWindowProperty(name,cv2.WND_PROP_VISIBLE)<1: break
    finally: cv2.destroyAllWindows()

if __name__=='__main__':
    main()
