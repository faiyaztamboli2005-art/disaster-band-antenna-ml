cd "$(dirname "$0")"
python model.py "$1" "$2" 2>/dev/null | tail -1 > /dev/null
python -c "import json;d=json.load(open('runs/$1.json'));print(d['name'],'fr',round(d['fr_MHz'],2),'@433',round(d['s11_433'],2),'min',round(d['s11_min'],1),'eff',round(d.get('eff',0),3),'gain',round(d.get('gain_dBi',0),2),d['cells'],d['seconds'],'s')"
