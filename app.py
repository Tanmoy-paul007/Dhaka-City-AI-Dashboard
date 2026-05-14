from flask import Flask, render_template, request, jsonify
import joblib, json, os, random
import numpy as np

app = Flask(__name__, template_folder='ui/templates', static_folder='ui/static')

MODELS = {}
for name in ['traffic','air_quality','flood','energy','waste','emergency',
             'water_leak','crime','travel_comfort','area_risk']:
    path = f'models/{name}_model.pkl'
    if os.path.exists(path):
        MODELS[name] = joblib.load(path)

with open('models/metrics.json') as f:
    METRICS = json.load(f)

AREAS = ['Uttara','Gulshan','Banani','Dhanmondi','Mirpur','Motijheel',
         'Farmgate','Mohammadpur','Rampura','Bashundhara','Tejgaon',
         'Wari','Lalbagh','Khilgaon','Shyamoli','Agargaon']

ROADS = {
    'Uttara':      ['Airport Road','Uttara Sector-3 Road','Jasimuddin Avenue','Diabari Road'],
    'Gulshan':     ['Gulshan Avenue','Gulshan-2 Road-11','Kamal Ataturk Avenue','Gulshan Circle Rd'],
    'Banani':      ['Banani Road-11','Banani DOHS Road','Kemal Ataturk Ave Ext','Banani Lake Road'],
    'Dhanmondi':   ['Satmasjid Road','Dhanmondi Road-2','Dhanmondi Road-8','Mirpur Rd (Dhanmondi)'],
    'Mirpur':      ['Mirpur-10 Circle','Pallabi Road','Mirpur DOHS Main Rd','Kafrul Road'],
    'Motijheel':   ['Dilkusha Commercial Rd','Shapla Chattar Road','Rajuk Avenue','VIP Road'],
    'Farmgate':    ['Kazi Nazrul Islam Ave','Farm Gate Main Road','Indira Road','Green Road'],
    'Mohammadpur': ['Tajmahal Road','Asad Avenue','Ring Road (Mohammadpur)','Nabinagar Housing Rd'],
    'Rampura':     ['Rampura Bridge Road','DIT Road Rampura','Badda Link Road','Rampura Bazar Rd'],
    'Bashundhara': ['Bashundhara Main Road','Purbachal Expressway','Bashundhara R/A Rd','Notun Bazar Rd'],
    'Tejgaon':     ['Tejgaon Industrial Rd','Tejkunipara Link Road','Kawran Bazar Road','Old Airport Rd'],
    'Wari':        ['Johnson Road','Wari Circular Road','Tipu Sultan Road','Nawab Street'],
    'Lalbagh':     ['Lalbagh Road','Nazimuddin Road','Azimpur Road','Channel Road'],
    'Khilgaon':    ['Khilgaon Main Road','Taltola Road','Tilpapara Road','Rail Gate Road'],
    'Shyamoli':    ['Shyamoli Ring Road','Mirpur Road (Shyamoli)','Adabor Road','Housing Estate Rd'],
    'Agargaon':    ['Agargaon Main Road','Sher-e-Bangla Road','NHN Road','BCIC Colony Road'],
}

EMERGENCY_CONTACTS = {
    'Uttara': [
        {'type':'Hospital','name':'Uttara Crescent Hospital','phone':'02-8931081','distance_km':0.8,'eta_min':4},
        {'type':'Hospital','name':'Islami Bank Hospital Uttara','phone':'02-8914600','distance_km':1.4,'eta_min':6},
        {'type':'Police','name':'Uttara West Police Station','phone':'01713-373154','distance_km':1.1,'eta_min':5},
        {'type':'Fire','name':'Uttara Fire Station','phone':'02-8953344','distance_km':2.0,'eta_min':8},
        {'type':'Ambulance','name':'Uttara Ambulance Service','phone':'01755-660088','distance_km':0.5,'eta_min':3},
    ],
    'Gulshan': [
        {'type':'Hospital','name':'United Hospital Gulshan','phone':'10666','distance_km':0.6,'eta_min':3},
        {'type':'Hospital','name':'Square Hospital (Gulshan)','phone':'10616','distance_km':1.2,'eta_min':5},
        {'type':'Police','name':'Gulshan Police Station','phone':'01713-373155','distance_km':0.9,'eta_min':4},
        {'type':'Fire','name':'Gulshan Fire Station','phone':'02-9888022','distance_km':1.5,'eta_min':6},
        {'type':'Ambulance','name':'Gulshan Emergency Ambulance','phone':'01711-785566','distance_km':0.4,'eta_min':3},
    ],
    'Dhanmondi': [
        {'type':'Hospital','name':'Popular Medical Centre','phone':'9676767','distance_km':0.7,'eta_min':4},
        {'type':'Hospital','name':'Dhanmondi Clinic Ltd','phone':'9676600','distance_km':0.9,'eta_min':5},
        {'type':'Police','name':'Dhanmondi Police Station','phone':'01713-373156','distance_km':1.0,'eta_min':5},
        {'type':'Fire','name':'Dhanmondi Fire Station','phone':'02-8616333','distance_km':1.8,'eta_min':7},
        {'type':'Ambulance','name':'Dhanmondi Ambulance','phone':'01819-212121','distance_km':0.6,'eta_min':4},
    ],
    'Mirpur': [
        {'type':'Hospital','name':'National Inst of Neurosciences','phone':'02-9001000','distance_km':1.2,'eta_min':5},
        {'type':'Hospital','name':'Mirpur General Hospital','phone':'02-8053344','distance_km':1.8,'eta_min':7},
        {'type':'Police','name':'Mirpur Police Station','phone':'01713-373157','distance_km':1.4,'eta_min':6},
        {'type':'Fire','name':'Mirpur Fire Station','phone':'02-8014455','distance_km':2.2,'eta_min':9},
        {'type':'Ambulance','name':'Mirpur Ambulance Network','phone':'01678-900900','distance_km':0.9,'eta_min':5},
    ],
    'Banani': [
        {'type':'Hospital','name':'Banani General Hospital','phone':'02-9884400','distance_km':0.7,'eta_min':4},
        {'type':'Police','name':'Banani Police Station','phone':'01713-373160','distance_km':1.0,'eta_min':5},
        {'type':'Fire','name':'Banani Fire Station','phone':'02-9883344','distance_km':1.6,'eta_min':6},
        {'type':'Ambulance','name':'Banani Ambulance','phone':'01712-556677','distance_km':0.5,'eta_min':3},
    ],
    'Motijheel': [
        {'type':'Hospital','name':'BIRDEM General Hospital','phone':'02-9661551','distance_km':1.0,'eta_min':5},
        {'type':'Police','name':'Motijheel Police Station','phone':'01713-373158','distance_km':1.2,'eta_min':5},
        {'type':'Fire','name':'Motijheel Fire Station','phone':'02-9555001','distance_km':1.8,'eta_min':7},
        {'type':'Ambulance','name':'Motijheel Ambulance','phone':'01819-444555','distance_km':0.7,'eta_min':4},
    ],
}
for area in AREAS:
    if area not in EMERGENCY_CONTACTS:
        EMERGENCY_CONTACTS[area] = [
            {'type':'Hospital','name':f'{area} General Hospital','phone':'16000','distance_km':1.5,'eta_min':6},
            {'type':'Police','name':f'{area} Police Station','phone':'999','distance_km':1.2,'eta_min':5},
            {'type':'Fire','name':f'{area} Fire Station','phone':'199','distance_km':2.0,'eta_min':8},
            {'type':'Ambulance','name':'National Ambulance Service','phone':'01711-785566','distance_km':0.8,'eta_min':4},
        ]

FLOOD_SHELTERS = {
    'Uttara': [
        {'name':'Uttara High School Shelter','address':'Sector 4, Uttara, Dhaka','capacity':500,'phone':'01812-000001','facilities':['Food','Water','First Aid','Electricity'],'distance_km':1.2},
        {'name':'Diabari Cyclone Shelter','address':'Diabari, Uttara, Dhaka','capacity':800,'phone':'01812-000002','facilities':['Food','Water','Medical'],'distance_km':2.1},
    ],
    'Gulshan': [
        {'name':'Gulshan Model School Shelter','address':'Gulshan-1, Dhaka','capacity':400,'phone':'01812-000010','facilities':['Food','Water','First Aid'],'distance_km':0.9},
        {'name':'BTMC Bhaban Emergency Center','address':'Gulshan-2, Dhaka','capacity':600,'phone':'01812-000011','facilities':['Food','Water','Medical','Electricity'],'distance_km':1.5},
    ],
    'Mirpur': [
        {'name':'Mirpur Stadium Shelter','address':'Mirpur-10, Dhaka','capacity':2000,'phone':'01812-000020','facilities':['Food','Water','Medical','Electricity','Toilet'],'distance_km':0.8},
        {'name':'Pallabi School Emergency Center','address':'Pallabi, Mirpur','capacity':500,'phone':'01812-000021','facilities':['Food','Water','First Aid'],'distance_km':1.4},
    ],
    'Dhanmondi': [
        {'name':'Dhanmondi Govt School Shelter','address':'Road 5, Dhanmondi','capacity':450,'phone':'01812-000030','facilities':['Food','Water','First Aid','Electricity'],'distance_km':0.7},
        {'name':'Jigatola Community Center','address':'Jigatola, Dhanmondi','capacity':350,'phone':'01812-000031','facilities':['Food','Water'],'distance_km':1.3},
    ],
}
for area in AREAS:
    if area not in FLOOD_SHELTERS:
        FLOOD_SHELTERS[area] = [
            {'name':f'{area} School Emergency Shelter','address':f'Central {area}','capacity':400,'phone':'01812-999999','facilities':['Food','Water','First Aid'],'distance_km':1.5},
            {'name':f'{area} Community Cyclone Shelter','address':f'{area} Main Road','capacity':600,'phone':'01813-888888','facilities':['Food','Water','Medical','Electricity'],'distance_km':2.2},
        ]

def rng(seed, lo, hi):
    random.seed(int(seed)); return round(random.uniform(lo, hi), 2)

def area_seed(area, module):
    return sum(ord(c) for c in (area + module)) * 17

def predict_val(model_name, features_dict):
    m = MODELS.get(model_name)
    if not m: return None, None, []
    feats = m['features']
    X = np.array([[float(features_dict.get(f, 0)) for f in feats]])
    result = m['model'].predict(X)[0]
    proba = m['model'].predict_proba(X)[0] if hasattr(m['model'], 'predict_proba') else None
    if 'le' in m:
        label = m['le'].inverse_transform([int(result)])[0]
        classes = m['le'].classes_
    elif 'classes' in m:
        label = result; classes = m['classes']
    else:
        label = result; classes = []
    return label, proba, classes

# --- PAGES ---
@app.route('/')
def index(): return render_template('index.html', metrics=METRICS)
@app.route('/traffic')
def traffic(): return render_template('traffic.html', metrics=METRICS.get('traffic',{}), areas=AREAS)
@app.route('/air_quality')
def air_quality(): return render_template('air_quality.html', metrics=METRICS.get('air_quality',{}), areas=AREAS)
@app.route('/flood')
def flood(): return render_template('flood.html', metrics=METRICS.get('flood',{}), areas=AREAS)
@app.route('/energy')
def energy(): return render_template('energy.html', metrics=METRICS.get('energy',{}), areas=AREAS)
@app.route('/waste')
def waste(): return render_template('waste.html', metrics=METRICS.get('waste',{}), areas=AREAS)
@app.route('/emergency')
def emergency(): return render_template('emergency.html', metrics=METRICS.get('emergency',{}), areas=AREAS)
@app.route('/water_leak')
def water_leak(): return render_template('water_leak.html', metrics=METRICS.get('water_leak',{}), areas=AREAS)
@app.route('/crime')
def crime(): return render_template('crime.html', metrics=METRICS.get('crime',{}), areas=AREAS)
@app.route('/travel_comfort')
def travel_comfort(): return render_template('travel_comfort.html', metrics=METRICS.get('travel_comfort',{}), areas=AREAS)
@app.route('/area_risk')
def area_risk(): return render_template('area_risk.html', metrics=METRICS.get('area_risk',{}), areas=AREAS)
@app.route('/dashboard')
def dashboard(): return render_template('dashboard.html', metrics=METRICS, areas=AREAS)

# --- API: AREA STATS ---
@app.route('/api/area_stats')
def area_stats():
    module = request.args.get('module', 'traffic')
    return jsonify([{'area':a,'value':rng(area_seed(a,module),20,88),'roads':ROADS.get(a,[])} for a in AREAS])

# --- API: ROUTE RECOMMENDATION ---
@app.route('/api/route', methods=['POST'])
def route_recommend():
    data = request.json
    src  = data.get('source','Uttara')
    dst  = data.get('destination','Gulshan')
    hour = int(data.get('hour',14))
    peak = hour in [8,9,17,18,19,20]
    pf   = 1.4 if peak else 1.0

    src_roads = ROADS.get(src, ['Main Road','Side Road','Bypass Rd','Link Rd'])
    dst_roads = ROADS.get(dst, ['Destination Rd','Entry Rd','Exit Rd','Junction Rd'])
    connectors = ['Ring Road','Outer Circular Rd','Old Dhaka Rd','Tejgaon Link Rd','Pragati Sarani']
    bs = area_seed(src+dst,'route')
    bd = rng(bs, 5.0, 16.0)

    configs = [
        ('Fastest Route',     src_roads[0], connectors[0], dst_roads[0], 1.00, 1.05*pf),
        ('Low Traffic Route', src_roads[1], connectors[1], dst_roads[1], 1.28, 0.62*pf),
        ('Safest Route',      src_roads[2%len(src_roads)], connectors[2], dst_roads[2%len(dst_roads)], 1.15, 0.80*pf),
    ]
    routes = []
    for i,(name,r1,conn,r2,dm,tm) in enumerate(configs):
        s=bs+i*1337; dist=round(bd*dm,1)
        traffic=min(99,round(rng(s,25,78)*tm,1))
        spd=rng(s+1,22,55)*(1-traffic/250)
        tmin=round(dist/max(spd,5)*60,1)
        aqi=round(rng(s+2,42,138),1); safety=round(rng(s+3,42,90),1)
        flood_r='Low' if traffic<40 else 'Medium' if traffic<70 else 'High'
        tags=(['⚡ Fastest'] if i==0 else [])+(['🌿 Low Traffic'] if i==1 else [])+(['🛡 Safest'] if i==2 else [])
        tags+=(['🌊 Flood Risk'] if flood_r=='High' else [])+(['🏭 High AQI'] if aqi>100 else ['✓ Clean Air'])
        routes.append({'name':name,'roads':[r1,conn,r2],'distance_km':dist,'time_min':tmin,
                       'traffic_pct':traffic,'aqi':aqi,'safety':safety,'flood_risk':flood_r,
                       'fuel_l':round(dist*0.085,2),'recommended':False,'tags':tags,
                       'score':tmin*0.4+traffic*0.3+aqi*0.15+(100-safety)*0.15})
    best=min(routes,key=lambda r:r['score']); best['recommended']=True
    return jsonify({'routes':routes,'source':src,'destination':dst,'peak_hour':peak})

# --- API: VARIABLE-YEAR FORECAST ---
@app.route('/api/forecast')
def forecast():
    area   = request.args.get('area','Uttara')
    module = request.args.get('module','traffic')
    years  = max(1,min(int(request.args.get('years',20)),100))
    s=area_seed(area,module); base=rng(s,28,72); gr=rng(s+7,1.5,6.5)
    labels=[str(2025+i) for i in range(years+1)]
    return jsonify({
        'labels':labels,
        'base':     [round(min(100,base*((1+gr/100)**i)),1)       for i in range(years+1)],
        'optimistic':[round(min(100,base*((1+(gr-1.5)/100)**i)),1) for i in range(years+1)],
        'pessimistic':[round(min(100,base*((1+(gr+2)/100)**i)),1)  for i in range(years+1)],
        'base_val':round(base,1),'growth_pct':round(gr,2),
        'area':area,'module':module,'years':years,
        'milestones':{str(2025+yr):round(min(100,base*((1+gr/100)**yr)),1) for yr in [10,20,30,50,100] if yr<=years}
    })

# --- API: ALL-MODULE FORECAST (dashboard) ---
@app.route('/api/forecast_all')
def forecast_all():
    area  = request.args.get('area','Uttara')
    years = max(1,min(int(request.args.get('years',30)),100))
    MODS  = ['traffic','air_quality','flood','energy','waste','emergency','water_leak','crime','travel_comfort','area_risk']
    COLS  = ['#c8962a','#6b9e7a','#5a8fb5','#d4882a','#b87c45','#c45a4a','#7ab5d8','#9b6dff','#8ec49e','#e07060']
    labels=[str(2025+i) for i in range(years+1)]
    datasets=[]
    for mod,col in zip(MODS,COLS):
        s=area_seed(area,mod); base=rng(s,25,70); gr=rng(s+3,1.0,6.0)
        datasets.append({'label':mod.replace('_',' ').title(),'color':col,
                         'data':[round(min(100,base*((1+gr/100)**i)),1) for i in range(years+1)],
                         'base':round(base,1),'growth':round(gr,2)})
    return jsonify({'labels':labels,'datasets':datasets,'area':area,'years':years})

# --- API: EMERGENCY CONTACTS ---
@app.route('/api/emergency_contacts')
def emergency_contacts():
    area=request.args.get('area','Uttara')
    contacts=sorted(EMERGENCY_CONTACTS.get(area,EMERGENCY_CONTACTS['Uttara']),key=lambda c:c['distance_km'])
    return jsonify({'area':area,'contacts':contacts,'national_emergency':'999','ambulance':'199','fire':'199'})

# --- API: FLOOD SHELTERS ---
@app.route('/api/flood_shelters')
def flood_shelters():
    area=request.args.get('area','Uttara')
    return jsonify({'area':area,'shelters':sorted(FLOOD_SHELTERS.get(area,FLOOD_SHELTERS['Uttara']),key=lambda s:s['distance_km'])})

# --- API: PREDICT ALL ---
@app.route('/api/predict_all', methods=['POST'])
def predict_all():
    data=request.json; area=data.get('area','Uttara')
    hour=int(data.get('hour',14)); vc=float(data.get('vehicle_count',400))
    temp=float(data.get('temperature',30)); rain=float(data.get('rainfall_mm',10))
    aqi=float(data.get('aqi',100)); hum=float(data.get('humidity',70))
    s=area_seed(area,'all')
    def sp(model,fd):
        try:
            res,proba,classes=predict_val(model,fd)
            out={'prediction':res if isinstance(res,str) else round(float(res),2)}
            if proba is not None and len(classes):
                out['probabilities']=dict(zip([str(c) for c in classes],proba.round(3).tolist()))
            return out
        except: return {'prediction':None}
    traffic=sp('traffic',{'vehicle_count':vc,'avg_speed_kmph':38,'accident_count':2,'signal_delay_sec':55,'delay_minutes':12,'temperature':temp,'humidity':hum,'rainfall_mm':rain,'hour':hour,'day_of_week':1})
    aq=sp('air_quality',{'pm25':aqi*0.42,'pm10':aqi*0.58,'no2':28,'so2':14,'co_level':2.2,'ozone_level':58,'temperature':temp,'humidity':hum,'wind_speed':9,'vehicle_count':vc})
    flood=sp('flood',{'rainfall_mm':rain,'river_level':3.8,'drain_blockage_percent':38,'water_depth_cm':max(0,rain/4),'temperature':temp,'humidity':hum,'wind_speed':11})
    energy=sp('energy',{'temperature':temp,'humidity':hum,'hour':hour,'day_of_week':1,'vehicle_count':vc,'transformer_load_percent':68,'renewable_energy_usage_percent':18})
    waste=sp('waste',{'waste_bin_fill_percent':rng(s,42,88),'waste_collection_delay_hours':7,'waste_generation_kg':185,'temperature':temp,'humidity':hum,'day_of_week':1})
    emg=sp('emergency',{'nearest_hospital_distance_km':rng(s+1,1,7),'nearest_fire_station_distance_km':rng(s+2,2,11),'nearest_police_station_distance_km':rng(s+3,0.5,5),'active_incident_count':3,'vehicle_count':vc,'rainfall_mm':rain,'hour':hour})
    water=sp('water_leak',{'water_pipe_age_years':rng(s+4,5,38),'water_pressure':5.2,'maintenance_history_count':6,'rainfall_mm':rain,'temperature':temp})
    cr=sp('crime',{'temperature':temp,'hour':hour,'day_of_week':1,'cctv_coverage_percent':rng(s+5,22,78),'vehicle_count':vc,'theft_count':rng(s+6,0,14),'assault_count':rng(s+7,0,7)})
    comfort=sp('travel_comfort',{'temperature':temp,'humidity':hum,'rainfall_mm':rain,'aqi':aqi,'vehicle_count':vc,'accident_count':2,'visibility_km':9,'wind_speed':10})
    risk=sp('area_risk',{'aqi':aqi,'water_depth_cm':max(0,rain/4),'crime_rate':cr.get('prediction',40) if isinstance(cr.get('prediction'),(int,float)) else 40,'emergency_eta_minutes':emg.get('prediction',12) if isinstance(emg.get('prediction'),(int,float)) else 12,'vehicle_count':vc,'rainfall_mm':rain,'accident_count':2})
    v=aq.get('prediction',100); aq['level']='Good' if isinstance(v,(int,float)) and v<50 else 'Moderate' if isinstance(v,(int,float)) and v<100 else 'Unhealthy' if isinstance(v,(int,float)) and v<200 else 'Very Unhealthy' if isinstance(v,(int,float)) else 'Unknown'
    v=risk.get('prediction',50); risk['level']='Very Safe' if isinstance(v,(int,float)) and v<20 else 'Safe' if isinstance(v,(int,float)) and v<40 else 'Moderate' if isinstance(v,(int,float)) and v<60 else 'Risky' if isinstance(v,(int,float)) and v<80 else 'Dangerous' if isinstance(v,(int,float)) else 'Unknown'
    v=comfort.get('prediction',60); comfort['rating']='Excellent' if isinstance(v,(int,float)) and v>80 else 'Good' if isinstance(v,(int,float)) and v>60 else 'Fair' if isinstance(v,(int,float)) and v>40 else 'Poor' if isinstance(v,(int,float)) else 'Unknown'
    v=energy.get('prediction',3000); energy['level']='Low' if isinstance(v,(int,float)) and v<2000 else 'Medium' if isinstance(v,(int,float)) and v<3500 else 'High' if isinstance(v,(int,float)) else 'Unknown'
    v=emg.get('prediction',12); emg['urgency']='Low' if isinstance(v,(int,float)) and v<7 else 'Medium' if isinstance(v,(int,float)) and v<12 else 'High' if isinstance(v,(int,float)) and v<20 else 'Critical' if isinstance(v,(int,float)) else 'Unknown'
    v=cr.get('prediction',40); cr['level']='Safe' if isinstance(v,(int,float)) and v<25 else 'Low Risk' if isinstance(v,(int,float)) and v<50 else 'Medium Risk' if isinstance(v,(int,float)) and v<75 else 'High Risk' if isinstance(v,(int,float)) else 'Unknown'
    waste['overflow']=(waste.get('prediction')=='Overflow Risk!')
    return jsonify({'area':area,'traffic':traffic,'air_quality':aq,'flood':flood,'energy':energy,'waste':waste,'emergency':emg,'water_leak':water,'crime':cr,'travel_comfort':comfort,'area_risk':risk})

# --- PREDICTION ENDPOINTS ---
@app.route('/predict/traffic', methods=['POST'])
def p_traffic():
    res,proba,classes=predict_val('traffic',request.json)
    p=dict(zip([str(c) for c in classes],proba.round(3).tolist())) if proba is not None else {}
    return jsonify({'prediction':res,'probabilities':p,'confidence':round(float(max(proba))*100,1) if proba is not None else 0,'importance':METRICS.get('traffic',{}).get('feature_importance',{})})

@app.route('/predict/air_quality', methods=['POST'])
def p_aqi():
    res,_,_=predict_val('air_quality',request.json); v=round(float(res),1)
    return jsonify({'prediction':v,'level':'Good' if v<50 else 'Moderate' if v<100 else 'Unhealthy for Sensitive' if v<150 else 'Unhealthy' if v<200 else 'Very Unhealthy' if v<300 else 'Hazardous','importance':METRICS.get('air_quality',{}).get('feature_importance',{})})

@app.route('/predict/flood', methods=['POST'])
def p_flood():
    res,proba,classes=predict_val('flood',request.json)
    p=dict(zip([str(c) for c in classes],proba.round(3).tolist())) if proba is not None else {}
    return jsonify({'prediction':res,'probabilities':p,'confidence':round(float(max(proba))*100,1) if proba is not None else 0,'importance':METRICS.get('flood',{}).get('feature_importance',{})})

@app.route('/predict/energy', methods=['POST'])
def p_energy():
    res,_,_=predict_val('energy',request.json); v=round(float(res),1)
    return jsonify({'prediction':v,'level':'Low' if v<2000 else 'Medium' if v<3500 else 'High','importance':METRICS.get('energy',{}).get('feature_importance',{})})

@app.route('/predict/waste', methods=['POST'])
def p_waste():
    res,proba,classes=predict_val('waste',request.json)
    overflow=(str(res) in ['1','True','Overflow Risk!']) or (isinstance(res,(int,float)) and res==1)
    p={'No Overflow':round(float(proba[0]),3),'Overflow':round(float(proba[1]),3)} if proba is not None and len(proba)>=2 else {}
    return jsonify({'prediction':'Overflow Risk!' if overflow else 'No Overflow','overflow':overflow,'probabilities':p,'confidence':round(float(max(proba))*100,1) if proba is not None else 0})

@app.route('/predict/emergency', methods=['POST'])
def p_emg():
    res,_,_=predict_val('emergency',request.json); v=round(float(res),1)
    return jsonify({'prediction':v,'urgency':'Low' if v<7 else 'Medium' if v<12 else 'High' if v<20 else 'Critical','importance':METRICS.get('emergency',{}).get('feature_importance',{})})

@app.route('/predict/water_leak', methods=['POST'])
def p_water():
    res,proba,classes=predict_val('water_leak',request.json)
    p=dict(zip([str(c) for c in classes],proba.round(3).tolist())) if proba is not None else {}
    return jsonify({'prediction':res,'probabilities':p,'confidence':round(float(max(proba))*100,1) if proba is not None else 0,'importance':METRICS.get('water_leak',{}).get('feature_importance',{})})

@app.route('/predict/crime', methods=['POST'])
def p_crime():
    res,_,_=predict_val('crime',request.json); v=round(float(res),1)
    return jsonify({'prediction':v,'level':'Safe' if v<25 else 'Low Risk' if v<50 else 'Medium Risk' if v<75 else 'High Risk','importance':METRICS.get('crime',{}).get('feature_importance',{})})

@app.route('/predict/travel_comfort', methods=['POST'])
def p_comfort():
    res,_,_=predict_val('travel_comfort',request.json); v=round(min(100,max(0,float(res))),1)
    return jsonify({'prediction':v,'rating':'Excellent' if v>80 else 'Good' if v>60 else 'Fair' if v>40 else 'Poor','importance':METRICS.get('travel_comfort',{}).get('feature_importance',{})})

@app.route('/predict/area_risk', methods=['POST'])
def p_risk():
    res,_,_=predict_val('area_risk',request.json); v=round(min(100,max(0,float(res))),1)
    return jsonify({'prediction':v,'level':'Very Safe' if v<20 else 'Safe' if v<40 else 'Moderate' if v<60 else 'Risky' if v<80 else 'Dangerous','importance':METRICS.get('area_risk',{}).get('feature_importance',{})})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
