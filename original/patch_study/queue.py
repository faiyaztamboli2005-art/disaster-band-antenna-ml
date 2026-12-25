import subprocess,json
B=json.loads('{"L":158.15,"fx":-45,"res":4,"nz":3}')
cases={'free':{},'free_fineair':{'fineair':1},'free_finemesh':{'res':2.5,'nz':4}}
for m in ['wet_soil','muscle','concrete']:
    for side,gap in [('front',10),('front',30),('back',10)]:
        cases[f'{m}_{side}{gap}']={'env':[m,side],'gap':gap}
cases['metal_back10']={'env':['metal','back'],'gap':10}
cases['metal_front30']={'env':['metal','front'],'gap':30}
# manufacturing / design checks
cases.update(er_low={'er':4.676},er_high={'er':5.076},gnd20={'margin':20},gnd80={'margin':80},tand_low={'tand':0.005})
for n,c in cases.items():
    subprocess.run(['timeout','1500','bash','run.sh',n,json.dumps({**B,**c})])
print('DONE',flush=True)
