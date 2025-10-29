import sys,time,math
from coppeliasim_zmqremoteapi_client import RemoteAPIClient
ports=[int(x) for x in sys.argv[1:]]
for p in ports:
    try:
        c=RemoteAPIClient('localhost',p); s=c.getObject('sim'); s.setStepping(True)
        try: s.startSimulation()
        except: pass
        time.sleep(0.5)
        print(f'[PRE] port {p}: OK (sim started)')
    except Exception as e:
        print(f'[PRE] port {p}: FAIL', e)
