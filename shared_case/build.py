"""Rebuild the shared benchmark from an IES_UNIFIED checkout. No solver required."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent


def subdivide(x):
    # Limited intrahour slope, zero at turning points. Preserve each hourly mean.
    left = x - np.r_[x[0], x[:-1]]
    right = np.r_[x[1:], x[-1]] - x
    slope = np.where(left * right > 0, np.sign(left)*np.minimum(abs(left), abs(right)), 0)
    return (x[:, None] + slope[:, None]*np.array([-.375, -.125, .125, .375])).ravel()


def make(folder, p):
    import openpyxl
    ws = openpyxl.load_workbook(folder/'01_模型/data/ch3_case_input.xlsx', data_only=True)['day_ahead']
    fields, *rows = ws.values
    assert fields == ('WT','PV','LoadE','LoadH','LoadG') and len(rows)==24
    wt, pv, load, heat, gas = np.array(rows, float).T
    met = folder/'06_预测算法/data/pv_2019_xinjiang.csv'
    first = (p['time']['profile_day_1based']-1)*96
    temp = np.loadtxt(met, delimiter=',', skiprows=1, usecols=2)[first:first+96]
    hour = np.arange(96)/4
    h = p['hvac']
    start, stop = h['work_h']
    gain = np.where(((hour>=start)&(hour<stop))[:,None], h['gain_work_kWth'], h['gain_off_kWth'])
    ac = ((temp[:,None]-h['initial_C'])*h['UA_kWth_K']+gain)/h['cop']
    ev = p['ev']
    charging = {}
    for g in ev['groups']:
        a,b = g['window_h']
        need = g['n']*g['kWh']*(g['target']-g['arrival'])
        charging[g['name']+'_kW'] = ((hour>=a)&(hour<b))*need/ev['eta_c']/(b-a)
    # Spread bus demand over spare transformer capacity; keep other services unchanged.
    bus = charging.pop('bus_kW')
    room = np.maximum(0., ev['site_charge_kW']-sum(charging.values()))*(bus>0)
    if room.sum() < bus.sum() or not room.any():
        raise ValueError('Insufficient charging headroom for reference bus service')
    charging['bus_kW'] = room*(bus.sum()/room.sum())
    m = p['market']
    price = np.array(m['buy_CNY_kWh'])
    # Original Ch3 proxy (sensitivity only); main case uses an external constant factor.
    proxy = p['carbon']['grid_base_kg_kWh']*(1.10-.22*(wt+pv)/(wt+pv).max()
            +.08*(price-price.min())/np.ptp(price))
    total = subdivide(load)
    return dict(hour=hour, gross_kW=total, fixed_kW=total-ac.sum(1)-sum(charging.values()),
                heat_kWth=np.repeat(heat,4), gas_kW_LHV=np.repeat(gas,4),
                wind_kW=subdivide(wt), pv_kW=subdivide(pv), outdoor_C=temp,
                buy_CNY_kWh=np.repeat(price,4), grid_kg_kWh=np.full(96,p['carbon']['grid_base_kg_kWh']),
                proxy_kg_kWh=np.repeat(proxy,4), **{f'hvac{i+1}_kW':x for i,x in enumerate(ac.T)}, **charging)


def aggregate(d):
    return {k:(np.arange(24) if k=='hour' else v.reshape(24,4).mean(1)) for k,v in d.items()}


def load_case():
    p = json.loads((ROOT/'campus.json').read_text())
    def read(name):
        x = np.genfromtxt(ROOT/name, names=True, delimiter=',')
        return {k:x[k] for k in x.dtype.names}
    return p,read('da24.csv'),read('id96.csv')


if __name__=='__main__':
    p = json.loads((ROOT/'campus.json').read_text())
    data = make(Path(sys.argv[1]),p)
    for name, d in [('id96.csv',data),('da24.csv',aggregate(data))]:
        np.savetxt(ROOT/name, np.stack(list(d.values()),1), fmt='%.10g',
                   delimiter=',', header=','.join(d), comments='')
