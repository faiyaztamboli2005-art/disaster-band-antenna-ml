import subprocess,json
B=dict(L=158.15,fx=-45,res=3,nz=4,margin=40)
for m in ['wet_soil','muscle']:
    subprocess.run(['timeout','2000','bash','run.sh',f'chk_{m}_front10',json.dumps({**B,'env':[m,'front'],'gap':10})])
print('DONE')
