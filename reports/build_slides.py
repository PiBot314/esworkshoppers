"""Final presentation on the QIDK end-evaluation template's layout: python3 reports/build_slides.py   (needs python-pptx)
Embeds assets/demo.mp4 on the demo slide when it exists."""
import pathlib
from pptx import Presentation
from pptx.util import Emu, Pt
from pptx.dml.color import RGBColor as C
from pptx.enum.shapes import MSO_SHAPE as M
from pptx.enum.text import PP_ALIGN as A, MSO_ANCHOR as V
R=pathlib.Path(__file__).resolve().parent; F=R/'figures'; VIDEO=R.parent/'assets/demo.mp4'
P=Presentation(); P.slide_width,P.slide_height=Emu(12192000),Emu(6858000)
X=Y=lambda v:Emu(int(v*914400)); fs=Pt
BL,INK,NAVY,GR,LT,WH=C(0x3A,0x86,0xFF),C(0x22,0x22,0x2A),C(0x1A,0x1A,0x2E),C(0x8D,0x99,0xAE),C(0xEA,0xF2,0xFF),C(255,255,255)
PU=BL; TITLE=next(l for l in P.slide_layouts if l.name=='Title Only')
TOTAL=13; N=[0]
def run(p,t,s,b=False,c=INK):
    for i,q in enumerate(t.split('**')):
        if q: r=p.add_run(); r.text=q; r.font.size=fs(s); r.font.bold=b or i%2==1; r.font.color.rgb=c
def text(s,x,y,w,h,lines,size=18,c=INK,b=False,al=None,gap=6):
    f=s.shapes.add_textbox(X(x),Y(y),X(w),Y(h)).text_frame; f.word_wrap=True
    for i,l in enumerate([lines] if isinstance(lines,str) else lines):
        p=f.paragraphs[0] if i==0 else f.add_paragraph(); run(p,l,size,b,c); p.space_after=fs(gap)
        if al: p.alignment=al
def slide(title,notes='',num=True):
    s=P.slides.add_slide(TITLE)
    for ph in list(s.placeholders):
        if ph.placeholder_format.type not in (1,3): ph._element.getparent().remove(ph._element)
    r=s.shapes.add_shape(M.RECTANGLE,X(.81),Y(.45),X(1.06),Y(.075)); r.fill.solid(); r.fill.fore_color.rgb=BL; r.line.fill.background()
    t=s.shapes.title; t.left,t.top,t.width,t.height=X(.7),Y(.55),X(12),Y(.75); f=t.text_frame; f.clear(); f.vertical_anchor=V.MIDDLE
    run(f.paragraphs[0],title,32,True,NAVY); f.paragraphs[0].alignment=A.LEFT
    N[0]+=1; text(s,11.6,7.02,1.2,.35,f'{min(N[0],TOTAL)} / {TOTAL}',12,GR,al=A.RIGHT)
    s.notes_slide.notes_text_frame.text=notes; return s
def head(s,x,y,t,w=6): text(s,x,y,w,.4,t,19,BL,True)
def box(s,x,y,w,h,t,fill=LT,c=INK,size=15):
    r=s.shapes.add_shape(M.ROUNDED_RECTANGLE,X(x),Y(y),X(w),Y(h)); r.fill.solid(); r.fill.fore_color.rgb=fill; r.line.color.rgb=PU; r.line.width=Pt(1)
    f=r.text_frame; f.word_wrap=True; f.vertical_anchor=V.MIDDLE
    for a in('margin_left','margin_right'): setattr(f,a,X(.08))
    for i,l in enumerate(t.split('\n')):
        p=f.paragraphs[0] if i==0 else f.add_paragraph(); run(p,l,size,i==0,c); p.alignment=A.CENTER
def arrow(s,x,y,w=.35,h=.3,sh=M.RIGHT_ARROW):
    r=s.shapes.add_shape(sh,X(x),Y(y),X(w),Y(h)); r.fill.solid(); r.fill.fore_color.rgb=PU; r.line.fill.background()
def pic(s,n,x,y,w=None,h=None): s.shapes.add_picture(str(F/n),X(x),Y(y),X(w) if w else None,Y(h) if h else None)
def table(s,x,y,w,rows,widths,size=15,rh=.45):
    g=s.shapes.add_table(len(rows),len(rows[0]),X(x),Y(y),X(w),Y(rh*len(rows))).table
    for j,q in enumerate(widths): g.columns[j].width=X(w*q/sum(widths))
    for i,r in enumerate(rows):
        g.rows[i].height=Y(rh)
        for j,t in enumerate(r):
            k=g.cell(i,j); k.fill.solid(); k.fill.fore_color.rgb=PU if i==0 else (LT if i%2==0 else WH); k.vertical_anchor=V.MIDDLE
            k.margin_top=k.margin_bottom=Y(.03); run(k.text_frame.paragraphs[0],t,size,i==0,WH if i==0 else INK)
src=lambda s,t: text(s,.7,6.98,10.8,.35,t,11,GR)
# title
s=P.slides.add_slide(P.slide_layouts[6]); s.background.fill.solid(); s.background.fill.fore_color.rgb=NAVY
r=s.shapes.add_shape(M.RECTANGLE,X(1.07),Y(1.86),X(1.34),Y(.075)); r.fill.solid(); r.fill.fore_color.rgb=BL; r.line.fill.background()
s.shapes.add_picture(str(F/'iiit_logo.png'),X(8.88),Y(.41),X(3.85))
text(s,.97,2.15,8,.9,'Edge AI for Net Zero',44,WH,True)
text(s,.97,3.2,11.5,.6,'esworkingshoppers  |  Team [number]  |  [Members]  |  Project 3: Edge AI for Net Zero',20,GR)
text(s,.97,4.1,11.5,.5,'Prof: [name]              Mentor: Anuradha Vattem              TA: Lokabhiram Chintada',18,GR)
s.notes_slide.notes_text_frame.text='~10 s. One line: a self-running edge system that forecasts campus energy and flags abnormal readings on the Qualcomm QIDK.'
# 1
s=slide('Problem Statement','~25 s.'); head(s,.7,1.45,'Problem Definition')
for i,(a,b) in enumerate((('Today','Central dashboards collect and display energy, water and weather'),('Gap','Cloud-dependent and delayed; little on-site prediction or optimization'),('Need','Predict and advise on the device: fast, private, robust to bad links'))):
    box(s,.8+4.05*i,1.95,3.6,1.3,a+'\n'+b,size=15)
    if i<2: arrow(s,4.45+4.05*i,2.45)
head(s,.7,3.5,'Objectives')
table(s,.8,4.0,11.8,[['Objective','At mid-evaluation','Now'],['Forecast campus energy','LSTMs on replayed test data','Weather + calendar models, scored on the same rows as baselines'],['Run on the edge','3 models on the NPU','Live every 15 min, unattended; CPU / NPU placed by measurement'],['Detect faults','Injected faults in a replay','Live flags, explained by an on-board assistant'],['Support net-zero decisions','Planned','Carbon ledger, solar what-if, battery study']],[2.2,2.4,5],14,.5)
# 2
s=slide('Motivation','~25 s. End of minute 1. Solar alone is not enough: night load. Ledger details: Appendix B.'); head(s,.7,1.45,'Domain Overview'); head(s,.7,4.55,'Existing Work'); head(s,6.9,4.55,'Existing Gaps')
pic(s,'dashboard_whatif_crop.png',.8,1.95,w=6.9)
text(s,8.0,1.95,4.7,2.5,['**Campus 2025: about 2,337 t CO₂ net, not net zero** (323 days with data)','Grid 3,393 MWh; 3 clean solar meters 273 MWh','Solar alone needs ≈ 13 × today\'s measured output **and** storage or export'],16)
text(s,.7,5.0,5.8,1.9,['Dashboards and building-management platforms collect and show','LSTM and CNN-LSTM sensor forecasting (papers cited at mid-evaluation)'],15)
text(s,6.9,5.0,5.8,1.9,['Little on-device prediction or advice; delay and link dependence','Open question for us: **which processor** suits which model?'],15)
# 3
s=slide('Methodology: Algorithm Description','~50 s. LightGBM: lags and calendar, right for one year of data. LSTM: one shared solar model. Mid-eval had LSTMs only.')
head(s,.7,1.45,'Algorithm / Model Overview')
table(s,.8,1.95,11.8,[['','LightGBM','Guided LSTM','Detector'],['Task','Grid 1 h, 24 h','Solar 1 h + 24 h, all plants','Flag abnormal readings'],['Inputs','Lags, calendar, weather, clear-sky','24 h past + future weather and sun','Actual − forecast, by hour'],['Model','Boosted trees','2 × 64 LSTM + dense head','Median ± hourly limit (2 % false flags)'],['State','Shadow on the board','Tested on the board','Live on the deployed LSTMs; new one in shadow']],[1,3.2,3.4,3.7],15,.55)
head(s,.7,5.0,'Why this Algorithm?')
text(s,.7,5.45,11.9,1.4,['**LightGBM** is ahead or tied with the LSTM on every target with one year of data','**LSTM:** ties on solar, where one model serves all plants and suits NPU batching','**Detector:** the 1 h forecast catches 51 % of 1 h, −40 % faults at every reading (2 % false flags; synthetic API history)'],16,gap=4)
# 4
s=slide('Methodology: Implementation Pipeline','~45 s. Left to right. New since mid-eval: live ingestion, weather, LightGBM, shadow mode, assistant, net zero.')
head(s,.7,1.45,'End-to-End Pipeline')
x=[.8,3.22,5.64,8.06,10.48]
for i,t in enumerate(('Inputs\nCampus API, weather, calendar','Features\n15-min bins, clean, lags','Forecast\nLSTM on NPU (live)\nLightGBM on CPU (shadow)','Check\nResidual vs hourly limit','Explain\nDashboard + on-board assistant')):
    box(s,x[i],1.95,2.05,1.5,t,size=14)
    if i<4: arrow(s,x[i]+2.06,2.55)
box(s,.8,3.7,11.73,.55,'QIDK, Snapdragon 8 Gen 3: starts on boot, runs every 15 min, catches up after outages',BL,WH,15)
text(s,.7,4.4,12,.9,['**Offline:** audit → train → quantize → x86 emulator → package → board check (dB vs FP32)','**Parity:** the board\'s features give identical predictions to training on 31,000 API origins'],15,gap=3)
head(s,.7,5.2,'Tools & Frameworks Used')
table(s,.8,5.65,11.8,[['Train','Quantize / convert','On the board'],['PyTorch, LightGBM, ONNX','AIMET, QAIRT 2.47 (x86 HTP emulator)','QNN HTP, C++ server, SvelteKit on Bun, llama.cpp (Qwen3-4B)']],[3,4,6],14,.5)
# 5
s=slide('Methodology: Algorithm to CPU / NPU Mapping','~70 s. KEY SLIDE. Small trees: CPU. Many networks in one call: NPU. An NPU call costs ~0.7-0.8 ms whatever its size. Live trees on the NPU: 2.5 ms.')
head(s,.7,1.45,'Stages Mapped to CPU / GPU / NPU'); pic(s,'mapping.png',.6,1.9,w=6.6)
table(s,7.4,2.0,5.3,[['Where','Stage'],['CPU','Features, grid trees, checks, assistant'],['NPU','LSTMs (live); fused + batched solar (tested)'],['GPU','Idle; assistant tried in a small test']],[1,4.2],14,.5)
text(s,7.4,4.1,5.3,1.2,['**Trees: CPU** 0.0035 vs 1.5 ms, same R² (0.930)','**NPU** wins by sharing a call: six plants 29.5 → 11.5 ms','One window at a time, the CPU is faster for our deployed LSTMs'],14,gap=3)
head(s,.7,5.3,'Model Conversion & Quantization',8)
text(s,.7,5.75,12,1.2,['PyTorch → ONNX → AIMET / QAIRT: **8-bit weights, 16-bit activations** (W8A8 passed in simulation at 41 dB, failed on the NPU at 15 dB)','Board vs FP32: solar 52.9 / 46.4 dB, grid LSTM 50.8 dB (target 44); fuse only within a family'],15,gap=3)
# 6
s=slide('Dataset','~40 s. Be upfront: the feed is synthetic, recorded by our board; accuracy is claimed only on real 2025 meters.')
head(s,.7,1.45,'Training Dataset (Existing / Online)',8)
table(s,.8,1.95,11.8,[['Dataset','What','Used for'],['Campus meters 2025 (existing, real)','15-min solar (6 plants) and grid substation','Training and testing: the only accuracy evidence'],['Open-Meteo, ERA5 (online)','Forecast and observed weather','Inputs; upper bound'],['Academic calendar, clear-sky','Term, exams, holidays; sun position','Inputs']],[3.3,4.2,4.4],15,.5)
head(s,.7,4.3,'Inference / Testing Dataset (Self-Collected)',8)
table(s,.8,4.8,11.8,[['Recorded by our board','Content','Note'],['27 Nov – 1 Dec, every 15 min','383 grid readings, every model\'s forecast, flags, weather','From the campus API, which serves synthetic 2026 data: tests the running system, not accuracy']],[2.8,4.2,5],15,.6)
# 7
s=slide('Performance Evaluation','~60 s. Our deployed 1 h model only equals persistence; we found that ourselves. Differences under 0.02 are noise.')
head(s,.7,1.45,'Performance Parameters'); text(s,.7,1.85,12,.4,'R² at the horizon (identical real 2025 test rows), dB vs FP32 on the board, ms per call',15)
head(s,.7,2.35,'Results'); pic(s,'accuracy.png',.6,2.75,w=7.2)
head(s,8.0,2.35,'Comparison with Baseline')
table(s,8.0,2.85,4.7,[['R²','Baseline','LightGBM'],['Grid 1 h','0.866','0.931'],['Grid 24 h','0.654','0.873'],['Solar 1 h','0.772','0.846'],['Solar 24 h','0.679','0.818']],[1.7,1.5,1.5],15,.42)
text(s,8.0,5.1,4.7,1.8,['Deployed 1 h grid LSTM: 0.862, **no better than persistence**','Unseen months: grid 0.888 (1 h), 0.713 (24 h)'],15)
src(s,'Blocked test weeks. Intervals and rolling-origin: Appendix C.')
# 8
s=slide('Optimizations','~50 s. Each row is a before and after. Per-row weights made solar 24 h pass.')
head(s,.7,1.45,'Optimizations Applied: Before vs. After',9)
table(s,.8,2.0,11.8,[['Optimization','Before','After'],['Per-row weights, solar 24 h (emulator)','42.0 dB','**46.5 dB** (46.4 on the board; target 44)'],['Grid 1 h calibration, 100 → 500 windows (emulator)','34.7 dB','**51.3 dB** (50.8 on the board)'],['Fuse solar 1 h + 24 h','7.8 ms, 2 calls','**4.9 ms**, 1 call'],['Batch six plants','29.5 ms, 6 calls','**11.5 ms**, 1 call'],['Assistant prompt cached (first tool call)','49–60 s','**6–12 s**'],['Anomaly limits refitted to the live feed','3.4–13.7 % false flags','**0.8–2.2 %** (held-out)']],[5,3,4.1],16,.6)
text(s,.7,6.35,12,.5,'Grid and solar networks could not share one graph (19–26 dB), so we fuse only within a family.',15)
# 9
s=slide('Challenges','~35 s.'); head(s,.7,1.45,'Challenges Faced and How They Were Addressed',9)
table(s,.8,2.0,11.8,[['Challenge','Addressed by'],['Bad meters: frozen values, wrong signs, dropouts','Audit, sign fixes, fault-free days; masks for missing values'],['One year of data: small gains are noise','Same rows for every method, 95 % intervals, unseen-month tests'],['8-bit passed in simulation, failed on the NPU','16-bit activations, per-row weights, always checked on the board'],['Weather could not resolve on Android','Own DNS lookup; USB relay as a fallback'],['Link outages','Two Wi-Fi networks, USB fallback, automatic catch-up'],['Live feed is synthetic','Used only to calibrate and test the system; never for accuracy']],[5,6.5],16,.62)
# 10
s=slide('Working Demo','DEMO, ~2 min, QIDK only. Board and its processes; Live page: NPU ms; NPU lab run; inject a fault, flag at the next check; ask the assistant why. Backup video on this slide: pause and explain.')
head(s,.7,1.45,'End-to-End Working on Device'); text(s,.7,1.85,12,.4,'All on the QIDK: live check → run on the NPU → inject a fault → flagged → the on-board assistant explains',16)
head(s,.7,2.35,'Demo Video / Screenshots')
if VIDEO.exists(): s.shapes.add_movie(str(VIDEO),X(.8),Y(2.85),X(6.9),Y(3.88),poster_frame_image=str(F/'demo_poster.png'),mime_type='video/mp4')
else: pic(s,'dashboard_live.png',.8,2.85,h=3.95)
table(s,7.9,2.85,4.8,[['On the board','What to look for'],['Live check','NPU ms, forecast vs actual'],['NPU lab','One run on the Hexagon NPU'],['Injected fault','Flag at the next 15-min check'],['Assistant','Qwen3-4B on the board CPU']],[1.6,3],15,.6)
# 11
s=slide('Results on Collected Data','~30 s. Synthetic feed, 4 days: a system test. LightGBM works 1 h ahead, others 15 min.'); head(s,.7,1.45,'Results')
table(s,.8,1.95,11.8,[['378 common bins','Forecast made','R²','MAE (kW)','Flags'],['New LightGBM 1 h, CPU (same on the NPU)','1 h ahead','0.681','39.6','12'],['Deployed LSTM','15 min ahead','0.653','48.5','10'],['guided_h4 (registered LSTM)','15 min ahead','0.700','39.2','10'],['Persistence','15 min ahead','0.551','34.4','–'],['New LightGBM 24 h','24 h ahead','0.255','79.1','–']],[4.6,2.3,1.3,1.7,1.2],15,.45)
head(s,.7,4.85,'Observations')
text(s,.7,5.3,12,1.6,['All 383 grid readings checked; NPU and CPU trees agree to 0.2 kW on average','**Of 12 flags, 9 look like meter dropouts and 3 are echoes exactly 1 h later**','The 24 h model is weak on this feed; persistence has the lowest typical error (MAE)'],16,gap=4)
src(s,'Synthetic campus feed recorded 27 Nov – 1 Dec: tests the running system, not accuracy.')
# 12
s=slide('Project Outcomes','~40 s. Battery: hypothetical, offline, peaks not energy or carbon. Close with the pitch.')
head(s,.7,1.45,'Key Outcomes')
text(s,.7,1.9,6.0,2.4,['**Runs unattended** on the board; recovers after outages','**Beats the baselines** on real 2025 data; 46–53 dB on the NPU','**CPU / NPU placement measured**, not assumed','**Better forecast, better decision:** hypothetical 500 kWh battery cuts the 638 kW daily peak by 28 kW (7 with last week\'s profile). Offline; peaks, not energy or carbon'],16,gap=5)
pic(s,'peak_shaving.png',7.1,1.5,w=5.6)
head(s,.7,5.0,'Limitations & Future Work')
text(s,.7,5.45,12,1.5,['No control, so no measured savings; one year of real data; no power meter, so no energy-per-inference claim','New models in shadow (grid) or board-tested (solar), not yet live','**Next:** full shadow week then promote grid; solar on the NPU live; ignore dropout echoes; real 2026 data'],16,gap=4)
# 13
s=slide('Thank You / Q&A','5 min Q&A.'); text(s,.7,2.4,12,1,'Thank You',40,NAVY,True); text(s,.7,3.4,12,.8,'Questions & Answers',26,BL,True)
text(s,.7,4.5,12,1,'Appendix: brief coverage, net-zero ledger, accuracy, distilled networks, battery study, mid-evaluation models',16,GR)
# appendix
slide('Appendix','Refer to these during Q&A.')
s=slide('Appendix A: against the problem statement')
table(s,.7,1.5,11.9,[['Asked for','Evidence','Level'],['On-site analytics','15-min loop on the board','Done'],['Predictive modelling','LSTM on the NPU live; LightGBM in shadow','Done'],['Low latency','3–12 ms NPU, 0.0035 ms CPU trees','Done'],['Unreliable connectivity','Two Wi-Fi networks, USB fallback, catch-up; new forecasts need the API','Done'],['Privacy','Inference and assistant on the board; data and weather fetched over the network','Done'],['Resource optimization / local decisions','Flags, what-if, battery study: advisory','Partial'],['Multimodal','Meters, weather, calendar; water, air quality, rooms in map and assistant; no camera or audio','Partial'],['Energy efficiency','NPU runs 4–10 °C cooler than CPU runs; no power meter','Partial'],['Distributed intelligence','One edge node','Partial']],[3,7.5,1.3],14,.5)
s=slide('Appendix B: net-zero ledger (2025)')
table(s,.7,1.5,11.9,[['Measured 2025, 323 days with data','Value'],['Grid electricity','3,393 MWh, 2,375 t CO₂'],['Solar (3 clean meters only)','273 MWh, 191 t avoided'],['Trees absorb (estimate)','about 38 t'],['Net','about 2,337 t: not net zero'],['Doubling that solar','−191 t'],['Zero by solar alone','about 13 × today\'s measured solar, with storage or export'],['Without storage or export','at least 1,118 t remains (night load)']],[5,6.5],16,.5)
text(s,.7,5.8,12,1.1,['Grid factor 0.7 kg/kWh (project document); diesel factor and tree growth assumed; trees for a full year against 323 days; the true solar multiple is lower because only 3 meters count.'],15)
s=slide('Appendix C: accuracy in detail (R²)')
table(s,.7,1.5,11.9,[['Target','Best baseline','LightGBM','LSTM','LSTM − LightGBM, blocked [95 %]'],['Solar 1 h','0.772 / 0.744','0.846 / 0.802','0.841 / 0.783','−0.005 [−0.012, +0.003]'],['Solar 24 h','0.679 / 0.598','0.818 / 0.744','0.813 / 0.751','−0.006 [−0.028, +0.013]'],['Grid 1 h','0.866 / 0.845','0.931 / 0.888','0.914 / 0.784','−0.017 [−0.025, −0.011]'],['Grid 24 h','0.654 / 0.626','0.873 / 0.713','0.774 / 0.705','−0.099 [−0.183, −0.040]']],[1.6,2.2,2.2,2.2,3.5],16,.6)
text(s,.6,4.7,12,1.8,['Blocked test weeks / rolling-origin (each month predicted from earlier months only).','Weather gain, LightGBM: solar 24 h +0.055 [+0.016, +0.107], grid 24 h +0.029 [+0.012, +0.052]; at 1 h about +0.004.'],17)
s=slide('Appendix D: networks that match the trees, and model size')
table(s,.7,1.5,11.9,[['Grid 1 h','Parameters','Test R²'],['LightGBM','–','0.930'],['MLP 32 × 32, trained on the truth','4.2k','0.919'],['MLP 32 × 32, distilled from LightGBM','4.2k','0.931'],['LSTM, 14k to 887k parameters','14k–887k','0.908–0.918']],[6,3,3],17,.6)
text(s,.6,4.7,12,1.8,['The distilled MLP is FP32 on the laptop: not built for the NPU yet. At 24 h it trails (best 0.842 vs 0.870).','The training target matters more than size: one year of data, not capacity, is the limit.'],17)
s=slide('Appendix E: battery study, both sizes')
table(s,.7,1.5,11.9,[['Plan from','500 kWh / 125 kW: peak cut [95 %]','1000 kWh / 250 kW: peak cut [95 %]'],['Same time yesterday','−13.1 [−31.1, 5.1]','2.5 [−19.1, 23.5]'],['Same time last week','6.9 [−9.9, 23.3]','6.1 [−15.2, 26.1]'],['Deployed 24 h LSTM','2.6 [−14.5, 20.5]','12.9 [−5.5, 32.5]'],['New LSTM','14.3 [−1.8, 30.4]','28.5 [11.8, 45.7]'],['LightGBM','28.2 [16.8, 39.9]','42.1 [30.7, 54.0]'],['Perfect forecast','106.8 [97.3, 115.1]','139.0 [125.6, 151.6]']],[3.5,4.3,4.3],16,.55)
text(s,.6,5.6,12,1.2,['kW off the mean daily peak of 638 kW; 23 complete test days; 90 % round trip; starts and ends each day half full. LightGBM plans made 4 of 23 days worse at 500 kWh, 1 of 23 at 1000 kWh.'],16)
s=slide('Appendix F: mid-evaluation models on the board')
table(s,.7,1.5,11.9,[['Model','NPU time','vs FP32','R² before → after','Same fault verdicts'],['Campus 1 h','3.4 ms','48 dB','0.852 → 0.853','99.7 %'],['Campus 24 h','3.4 ms','46 dB','0.339 → 0.335','99.8 %'],['One plant','3.9 ms','52 dB','0.950 → 0.950','99.9 %']],[3,2,2,3,3],17,.6)
text(s,.6,4.2,12,1.5,['AIMET W8A16. These are the models still flagging live readings; their R² is on their own chronological test split (not comparable with the Performance Evaluation slide).'],16)
out=R/'Final_Presentation.pptx'; P.save(out); print(out,len(P.slides))
