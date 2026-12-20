"""Check a feasible physical reference, without optimizing it."""
import numpy as np
from build import aggregate, load_case


def check(p,d,dt):
    t = d['hour']
    np.testing.assert_array_equal(t,np.arange(0,24,dt))
    assert all(np.isfinite(v).all() for v in d.values())
    assert all((v>=0).all() for k,v in d.items() if k!='outdoor_C')
    np.testing.assert_allclose(d['buy_CNY_kWh'],np.repeat(p['market']['buy_CNY_kWh'],round(1/dt)))
    b = p['bes']
    assert b['min_kWh']<=b['initial_kWh']==b['terminal_kWh']<=b['max_kWh']
    e = p['ev']
    ev = np.zeros(len(t))
    for g in e['groups']:
        x = d[g['name']+'_kW']
        a,z = g['window_h']
        assert np.all(x[(t<a)|(t>=z)]==0) and x.max()<=g['charge_kW']*g['n']
        soc = g['arrival']+x.cumsum()*dt*e['eta_c']/(g['kWh']*g['n'])
        assert g['soc_min']-1e-8<=soc.min()<=soc.max()<=g['soc_max']+1e-8
        assert abs(soc[-1]-g['target'])<1e-7
        ev+=x
    assert ev.max()<=e['site_charge_kW']
    h = p['hvac']
    ac = np.stack([d[f'hvac{i}_kW'] for i in range(1,4)],1)
    assert (ac<=h['max_kWe']).all()
    ua = np.array(h['UA_kWth_K'])
    decay = np.exp(-dt*ua/h['C_kWhth_K'])
    temp = np.full(3,h['initial_C'])
    for j,hour in enumerate(t):
        on = h['work_h'][0]<=hour<h['work_h'][1]
        gain = h['gain_work_kWth' if on else 'gain_off_kWth']
        lo,hi = h['work_C' if on else 'off_C']
        temp = decay*temp+(1-decay)*(d['outdoor_C'][j]+(gain-h['cop']*ac[j])/ua)
        assert lo<=temp.min()<=temp.max()<=hi
    assert max(abs(temp-h['terminal_C']))<1e-6
    np.testing.assert_allclose(d['fixed_kW']+ev+ac.sum(1), d['gross_kW'], atol=1e-5,rtol=0)
    # Boiler starts on. CHP, CCS, P2G and BES are idle. All renewables used.
    gb = p['boiler']
    q = d['heat_kWth']
    assert gb['min_kWth']<=q.min()<=q.max()<=gb['max_kWth']
    assert max(abs(np.diff(q)))<=gb['ramp_kWth_h']*dt
    assert max(d['gas_kW_LHV']+q/gb['eta'])<=p['grid']['gas_max_kW_LHV']
    grid = d['gross_kW']-d['wind_kW']-d['pv_kW']
    assert -p['grid']['sell_max_kW']<=min(grid)<=max(grid)<=p['grid']['buy_max_kW']
    co = p['carbon']
    buy = grid.clip(min=0)
    base = dt*(buy@d['grid_kg_kWh']+co['gas_kg_kWh_LHV']*sum(q)/gb['eta'])
    quota = dt*(sum(buy)*co['grid_allowance_kg_kWh']+sum(q)/gb['eta']*co['gas_allowance_kg_kWh_LHV'])
    print(f'{dt} h | kWh: total {sum(d["gross_kW"])*dt:.2f}, fixed {sum(d["fixed_kW"])*dt:.2f}, HVAC {ac.sum()*dt:.2f}, EV {ev.sum()*dt:.2f} | EV peak {ev.max():.2f} kW | grid {grid.min():.2f}..{grid.max():.2f} kW | CO2 {base:.2f} kg, allocation proxy {quota:.2f} kg')


if __name__=='__main__':
    p,da,intra=load_case()
    for k,x in aggregate(intra).items():
        np.testing.assert_allclose(x,da[k],rtol=0,atol=1e-5)
    for d,dt in [(da,p['time']['da_h']),(intra,p['time']['id_h'])]:
        check(p,d,dt)
