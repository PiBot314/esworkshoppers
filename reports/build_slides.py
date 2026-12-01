"""Final presentation: python3 reports/build_slides.py [template.pptx]   (needs python-pptx)
With a template, its masters/layouts are kept and its sample slides removed."""
import sys, pathlib
from pptx import Presentation
from pptx.util import Emu, Pt
from pptx.dml.color import RGBColor as C
from pptx.enum.shapes import MSO_SHAPE as M
from pptx.enum.text import PP_ALIGN as A, MSO_ANCHOR as V
R=pathlib.Path(__file__).resolve().parent; F=R/'figures'
P=Presentation(sys.argv[1]) if len(sys.argv)>1 else Presentation()
if len(sys.argv)>1:
    ids=P.slides._sldIdLst
    for s in list(ids): P.part.drop_rel(s.rId); ids.remove(s)
else: P.slide_width,P.slide_height=Emu(12192000),Emu(6858000)
kx,ky=P.slide_width/13.333,P.slide_height/7.5
X=lambda v:Emu(int(v*kx)); Y=lambda v:Emu(int(v*ky)); fs=lambda p:Pt(p*min(kx,ky)/914400)
PU,INK,GR,LT,TE=C(0x70,0x30,0xA0),C(0x22,0x22,0x2A),C(0x66,0x66,0x70),C(0xF1,0xEA,0xF7),C(0x2A,0x9D,0x8F)
LAY=next((l for l in P.slide_layouts if l.name.lower()=='title only'),P.slide_layouts[min(5,len(P.slide_layouts)-1)])
def run(p,t,s,b=False,c=INK):
    for i,q in enumerate(t.split('**')):
        if q: r=p.add_run(); r.text=q; r.font.size=fs(s); r.font.bold=b or i%2==1; r.font.color.rgb=c
def text(s,x,y,w,h,lines,size=18,c=INK,b=False,al=None,gap=6):
    f=s.shapes.add_textbox(X(x),Y(y),X(w),Y(h)).text_frame; f.word_wrap=True
    for i,l in enumerate([lines] if isinstance(lines,str) else lines):
        p=f.paragraphs[0] if i==0 else f.add_paragraph(); run(p,l,size,b,c); p.space_after=fs(gap)
        if al: p.alignment=al
def slide(title,notes=''):
    s=P.slides.add_slide(LAY)
    for ph in list(s.placeholders):
        if ph.placeholder_format.type not in (1,3) : ph._element.getparent().remove(ph._element)
    t=s.shapes.title
    if t is not None:
        t.left,t.top,t.width,t.height=X(.6),Y(.3),X(12.1),Y(.8); f=t.text_frame; f.clear(); f.word_wrap=True; f.vertical_anchor=V.MIDDLE
        run(f.paragraphs[0],title,28,True,PU); f.paragraphs[0].alignment=A.LEFT
    else: text(s,.6,.35,12,.8,title,28,PU,True)
    r=s.shapes.add_shape(M.RECTANGLE,X(.6),Y(1.12),X(12.1),Y(.05)); r.fill.solid(); r.fill.fore_color.rgb=PU; r.line.fill.background()
    text(s,12.2,7.02,.8,.35,str(len(P.slides)),11,GR,al=A.RIGHT)
    s.notes_slide.notes_text_frame.text=notes; return s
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
            k=g.cell(i,j); k.fill.solid(); k.fill.fore_color.rgb=PU if i==0 else (LT if i%2==0 else C(255,255,255)); k.vertical_anchor=V.MIDDLE
            k.margin_top=k.margin_bottom=Y(.03); run(k.text_frame.paragraphs[0],t,size,i==0,C(255,255,255) if i==0 else INK)
src=lambda s,t: text(s,.6,6.95,11.4,.4,t,11,GR)

# 1
s=slide('Edge AI for Net Zero','Opening, ~10 s. Name the team and the one-line pitch.')
text(s,.6,1.7,12,1.6,'A self-running edge system that forecasts campus energy and flags abnormal readings on the Qualcomm QIDK',30,INK,True)
text(s,.6,3.6,12,1.5,['Team esworkingshoppers','Guide: Anuradha Vattem   ·   TA: Lokabhiram Chintada','Embedded Systems Workshop, end evaluation'],20,GR)
# 2
s=slide('Problem: net-zero platforms show data, but decide little','PROBLEM, ~50 s (end of minute 1). Say the gap, then our four objectives. At mid-eval: three LSTMs quantized and replayed on the board.')
for i,(a,b) in enumerate((('Today','Central dashboards collect energy, water and weather'),('Gap','Cloud-dependent, delayed, little on-site analysis or optimization'),('Need','Predict and advise on the device: fast, private, robust to bad links'))):
    box(s,.6+4.15*i,1.5,3.8,1.55,a+'\n'+b,size=17)
    if i<2: arrow(s,4.43+4.15*i,2.1)
table(s,.6,3.45,12.1,[['Objective','At mid-evaluation','Now'],['Forecast campus energy','LSTMs, replayed test data','Weather + calendar models, checked on the same rows as baselines'],['Run on the edge','3 models on the NPU','Live every 15 min, unattended; CPU / NPU placed by measurement'],['Detect faults','Injected faults in a replay','Live flags, explained by an on-board assistant'],['Support net-zero decisions','Planned','Carbon ledger, solar what-if, battery study']],[2.2,2.6,5],15,.6)
# 3
s=slide('Challenges and datasets','METHODOLOGY starts (~7 min to the end of slide 10). ~45 s. Stress: the live API is synthetic, so it never supports an accuracy claim.')
table(s,.6,1.45,12.1,[['Dataset','What','Used for'],['Campus meters 2025 (existing, real)','15-min solar (6 plants) and grid substation','Training and testing: the only accuracy evidence'],['Open-Meteo, ERA5 (online)','Forecast and observed weather','Model inputs; upper bound'],['Academic calendar, clear-sky','Term, exams, holidays; sun position','Model inputs'],['Recorded on our board','Live API feed and every forecast since 27 Nov','Testing the running system (synthetic 2026 feed)']],[3.3,4.2,4.4],15,.5)
table(s,.6,4.25,12.1,[['Challenge','What we did'],['Bad meters: frozen values, wrong signs, dropouts','Audit, sign fixes, fault-free days only; masks for missing values'],['One year of data, so small gains are noise','Same rows for every method, 95 % intervals, unseen-month tests'],['8-bit passed in simulation, failed on the NPU (41 → 15 dB)','16-bit activations, per-row weights, always checked on the board'],['Network on an Android board','Two Wi-Fi networks, USB fallback, catch-up']],[5,6.5],15,.48)
# 4
s=slide('Pipeline: everything after the API runs on the board','~45 s. Walk left to right; say which parts are new since mid-eval: live ingestion, weather, shadow models, assistant, net zero.')
x=[.6,3.15,5.7,8.25,10.8]
for i,t in enumerate(('Inputs\nCampus API, weather, calendar','Features\n15-min bins, clean, lags','Forecast\nLSTM on NPU (live)\nLightGBM on CPU (shadow)','Check\nResidual vs hourly limit','Explain\nDashboard + on-board assistant')):
    box(s,x[i],1.6,2.05,1.75,t,size=15)
    if i<4: arrow(s,x[i]+2.12,2.3)
box(s,.6,3.75,12.25,.75,'Qualcomm QIDK, Snapdragon 8 Gen 3: starts on boot, every 15 min, catches up after outages',PU,C(255,255,255),16)
text(s,.6,4.85,12,2,['**Offline, on the laptop:** audit → train → AIMET / QAIRT quantize → x86 emulator → package → board check (dB vs FP32)','**New since mid-evaluation:** live ingestion, weather and calendar, LightGBM, fused and batched graphs, shadow mode, assistant, net-zero tools','**Feature parity:** the board\'s TypeScript features give identical predictions to training on 31,000 API origins'],17)
# 5
s=slide('Algorithms','~50 s. LightGBM: lookups over lags and calendar, right for one year. LSTM: one shared solar model. Detector: the forecast made 1 h earlier.')
table(s,.6,1.5,12.1,[['','LightGBM','Guided LSTM','Detector'],['Task','Grid 1 h, 24 h','Solar 1 h + 24 h, all plants','Flag abnormal readings'],['Inputs','Lags, calendar, weather, clear-sky','24 h past + future weather and sun','Actual − forecast, by hour'],['Model','Boosted trees','2 × 64 LSTM + dense head','Median ± hourly limit (2 % false flags)'],['Why','Best with one year of data','Plants share one model; suits NPU batching','Catches 51 % of 1 h, −40 % faults at every reading'],['State','Shadow on the board','Tested on the board','Live on the deployed LSTMs; new one in shadow']],[1,3.3,3.5,3.7],16,.7)
text(s,.6,5.95,12.1,.9,'Same rows for every model: LightGBM matches or beats the LSTM everywhere, so each workload gets the model **and** processor that measured best.',17,PU)
# 6
s=slide('Algorithm → CPU / NPU mapping, by measurement','~60 s. KEY SLIDE. Small trees: CPU. Many networks in one call: NPU. An NPU call costs ~0.7-0.8 ms whatever its size.')
pic(s,'mapping.png',.5,1.35,w=8.0)
box(s,8.8,1.5,3.9,1.2,'CPU\nGrid trees, features, checks, assistant',size=16); box(s,8.8,2.9,3.9,1.2,'NPU (Hexagon)\nLSTMs; fused + batched solar',size=16); box(s,8.8,4.3,3.9,1.0,'GPU\nIdle; assistant tested (small test)',size=16)
text(s,.6,5.5,12.1,1.3,['**Small trees belong on the CPU:** 0.0035 ms vs 1.5 ms, same accuracy (0.930)','**The NPU pays off when many networks share a call:** six plants 29.5 → 11.5 ms. One window at a time, the CPU is faster for our deployed LSTMs.'],17)
src(s,'Measured on the board (21–28 Nov). Live NPU server adds overhead: trees 2.5 ms live.')
# 7
s=slide('Optimizations','~50 s. Each one has a before and after. Per-row weights are what made solar 24 h pass.')
table(s,.6,1.45,12.1,[['Optimization','Before','After'],['Per-row weights, solar 24 h (emulator)','42.0 dB','**46.5 dB** (46.4 on the board; target 44)'],['Grid 1 h calibration, 100 → 500 windows (emulator, per-row)','34.7 dB','**51.3 dB** (50.8 on the board)'],['Fuse solar 1 h + 24 h','7.8 ms, 2 calls','**4.9 ms**, 1 call'],['Batch six plants','29.5 ms, 6 calls','**11.5 ms**, 1 call'],['Assistant prompt cached (first tool call)','49–60 s','**6–12 s**'],['Anomaly limits refitted to the live feed','3.4–13.7 % false flags','**0.8–2.2 %** (held-out)']],[5,3,4.1],17,.62)
text(s,.6,6.0,12.1,.8,'Quantization: 8-bit weights, 16-bit activations (W8A16). The grid and solar networks could not share one graph (19–26 dB), so we fuse only within a family.',16,GR)
# 8
s=slide('Forecast accuracy on real 2025 test weeks','~50 s. Deployed 1 h model equals persistence: we found that ourselves. Differences under 0.02 are noise.')
pic(s,'accuracy.png',.4,1.35,w=8.3)
text(s,8.9,1.6,4,5,['**Grid 1 h: 0.931** vs 0.866 persistence. Our deployed LSTM: 0.862, no better than persistence','**Grid 24 h: 0.873** vs 0.654','**Solar:** LSTM and LightGBM tie','**Unseen months** (rolling-origin): grid 1 h 0.888, 24 h 0.713','**Weather** adds +0.055 R² for solar a day ahead, almost nothing an hour ahead'],17,gap=10)
src(s,'R² at the horizon, identical rows, blocked test weeks; rolling-origin and intervals in the appendix / forecast_2025/README.md.')
# 9
s=slide('From forecast to decision: battery peak shaving','~45 s. Hypothetical battery, replayed on real days. Peaks, not energy or carbon.')
pic(s,'peak_shaving.png',.5,1.35,w=7.3)
text(s,8.1,1.6,4.7,5,['**500 kWh / 125 kW battery (hypothetical)**, planned at midnight from 24 h forecasts, replayed on 23 real 2025 days','**A better forecast gives a better plan:** 28 kW off a 638 kW peak, vs 7 kW with last week\'s profile','26 % of what a perfect forecast would give (107 kW)','It cuts peaks, **not energy or carbon**; offline, advisory, no control'],17,gap=10)
src(s,'95 % intervals resample days. forecast_2025/results/g1_peak_shaving.md')
# 10
s=slide('Net zero: where the campus stands (2025)','~45 s. Solar alone is not enough without storage or export, because of night load.')
pic(s,'dashboard_whatif.png',.5,1.4,w=7.0)
text(s,7.8,1.5,5,5.3,['**Net ≈ 2,337 t CO₂: not net zero** (323 days with data)','Grid 3,393 MWh = 2,375 t; trees ≈ 38 t','3 clean solar meters: 273 MWh, 191 t avoided','**Doubling that solar:** −191 t','**Zero by solar alone:** ≈ 13 × today\'s measured solar **and** storage or export; without either, night load leaves ≥ 1,118 t'],17,gap=9)
src(s,'Grid factor 0.7 kg/kWh (project document); diesel and tree growth assumed; trees for a full year; only 3 solar meters count.')
# 11
s=slide('Working demo: end to end on the device','DEMO, ~2 min. Live page: check the NPU ms. Inject a fault, show the earlier flag while waiting. Ask the assistant why. Net zero page. Backup: demo video. TODO: embed the video here.')
pic(s,'dashboard_live.png',.5,1.4,w=7.2)
table(s,7.95,1.5,4.85,[['Recorded on the board, 27 Nov–1 Dec',''],['Grid readings checked','383 of 383'],['LSTM call on the NPU','3–5 ms'],['New 1 h model, 1 h ahead','R² 0.681'],['Deployed LSTM, 15 min ahead','R² 0.653'],['Persistence, 15 min ahead','R² 0.551'],['New 24 h model','R² 0.255 (weak)'],['1 h model flags','12 of 378']],[3.1,1.75],14,.45)
text(s,7.95,5.3,4.85,1.6,['**Found live:** 9 of 12 flags look like meter dropouts; 3 are echoes exactly 1 h later'],16,PU)
src(s,'Synthetic campus feed: tests the running system, not accuracy. Scored on 378 bins common to all models.')
# 12
s=slide('Outcomes and limits','~30 s. Close with the pitch. Then Q&A: use the appendix.')
text(s,.6,1.4,5.9,.5,'Outcomes',20,PU,True); text(s,6.9,1.4,5.9,.5,'Honest limits and next steps',20,PU,True)
text(s,.6,2.0,5.9,4.6,['**Runs unattended** on the board, starts on boot, recovers after outages','**Beats the baselines** at 1 h and 24 h on real 2025 data','**NPU fidelity** 46–53 dB on the board','**CPU / NPU placement measured**, not assumed','**Decision support:** ledger, what-if, battery study','**Reproducible repo**'],18,gap=9)
text(s,6.9,2.0,5.9,4.6,['No control, so no measured savings','One year of real data; live feed is synthetic','New models in shadow (grid) or board-tested (solar)','No power meter: no energy-per-inference claim','**Next:** promote grid after a full shadow week, solar on the NPU live, ignore dropout echoes, real 2026 data'],18,gap=9)
# appendix
s=slide('Appendix A: against the problem statement')
table(s,.6,1.35,12.1,[['Asked for','Evidence','Level'],['On-site analytics','15-min loop on the board','Done'],['Predictive modelling','LSTM on the NPU live; LightGBM in shadow','Done'],['Low latency','3–12 ms NPU, 0.0035 ms CPU trees','Done'],['Unreliable connectivity','Two Wi-Fi networks, USB fallback, catch-up; new forecasts need the API','Done'],['Privacy','Inference and assistant on the board; data and weather fetched over the network','Done'],['Resource optimization / local decisions','Flags, what-if, battery study: advisory','Partial'],['Multimodal','Meters, weather, calendar; water, air quality, rooms in map and assistant; no camera or audio','Partial'],['Energy efficiency','NPU runs 4–10 °C cooler than CPU runs; no power meter','Partial'],['Distributed intelligence','One edge node','Partial']],[3,7.5,1.3],14,.5)
s=slide('Appendix B: accuracy in detail (R²)')
table(s,.6,1.4,12.1,[['Target','Best baseline','LightGBM','LSTM','LSTM − LightGBM, blocked [95 %]'],['Solar 1 h','0.772 / 0.744','0.846 / 0.802','0.841 / 0.783','−0.005 [−0.012, +0.003]'],['Solar 24 h','0.679 / 0.598','0.818 / 0.744','0.813 / 0.751','−0.006 [−0.028, +0.013]'],['Grid 1 h','0.866 / 0.845','0.931 / 0.888','0.914 / 0.784','−0.017 [−0.025, −0.011]'],['Grid 24 h','0.654 / 0.626','0.873 / 0.713','0.774 / 0.705','−0.099 [−0.183, −0.040]']],[1.6,2.2,2.2,2.2,3.5],16,.6)
text(s,.6,4.7,12,1.8,['Blocked test weeks / rolling-origin (each month predicted from earlier months only).','Weather gain, LightGBM: solar 24 h +0.055 [+0.016, +0.107], grid 24 h +0.029 [+0.012, +0.052]; at 1 h about +0.004.'],17)
s=slide('Appendix C: networks that match the trees, and model size')
table(s,.6,1.4,12.1,[['Grid 1 h','Parameters','Test R²'],['LightGBM','–','0.930'],['MLP 32 × 32, trained on the truth','4.2k','0.919'],['MLP 32 × 32, distilled from LightGBM','4.2k','0.931'],['LSTM, 14k to 887k parameters','14k–887k','0.908–0.918']],[6,3,3],17,.6)
text(s,.6,4.7,12,1.8,['The distilled MLP is FP32 on the laptop: not built for the NPU yet. At 24 h it trails (best 0.842 vs 0.870).','The training target matters more than size: one year of data, not capacity, is the limit.'],17)
s=slide('Appendix D: live shadow run, 378 common bins')
table(s,.6,1.4,12.1,[['Model','Forecast made','R²','MAE (kW)','Flags'],['New LightGBM 1 h (CPU)','1 h ahead','0.681','39.6','12'],['Same trees on the NPU','1 h ahead','0.681','39.6','12'],['Deployed LSTM','15 min ahead','0.653','48.5','10'],['guided_h4','15 min ahead','0.700','39.2','10'],['Persistence','15 min ahead','0.551','34.4','–'],['New LightGBM 24 h','24 h ahead','0.255','79.1','–']],[4,2.5,1.5,1.8,1.3],17,.55)
text(s,.6,5.6,12,1.2,['Synthetic feed, 4 days. NPU vs CPU trees: 0.2 kW apart on average. Ignoring checks whose starting reading was flagged would cut 12 flags to 9, but is tuned after the fact and blinds the detector to longer faults.'],16)
s=slide('Appendix E: battery study, both sizes')
table(s,.6,1.4,12.1,[['Plan from','500 kWh / 125 kW: peak cut [95 %]','1000 kWh / 250 kW: peak cut [95 %]'],['Same time yesterday','−13.1 [−31.1, 5.1]','2.5 [−19.1, 23.5]'],['Same time last week','6.9 [−9.9, 23.3]','6.1 [−15.2, 26.1]'],['Deployed 24 h LSTM','2.6 [−14.5, 20.5]','12.9 [−5.5, 32.5]'],['New LSTM','14.3 [−1.8, 30.4]','28.5 [11.8, 45.7]'],['LightGBM','28.2 [16.8, 39.9]','42.1 [30.7, 54.0]'],['Perfect forecast','106.8 [97.3, 115.1]','139.0 [125.6, 151.6]']],[3.5,4.3,4.3],16,.55)
text(s,.6,5.6,12,1.2,['kW off the mean daily peak of 638 kW; 23 complete test days; 90 % round trip; starts and ends each day half full. LightGBM plans made 4 of 23 days worse at 500 kWh, 1 of 23 at 1000 kWh.'],16)
s=slide('Appendix F: mid-evaluation models on the board')
table(s,.6,1.4,12.1,[['Model','NPU time','vs FP32','R² before → after','Same fault verdicts'],['Campus 1 h','3.4 ms','48 dB','0.852 → 0.853','99.7 %'],['Campus 24 h','3.4 ms','46 dB','0.339 → 0.335','99.8 %'],['One plant','3.9 ms','52 dB','0.950 → 0.950','99.9 %']],[3,2,2,3,3],17,.6)
text(s,.6,4.2,12,1.5,['AIMET W8A16. These are the models still flagging live readings; their R² is on their own chronological test split (not comparable with slide 8).'],16)
out=R/'Final_Presentation.pptx'; P.save(out); print(out,len(P.slides))
