"""
Shared dataset conditions, classifier settings, and encoder constants.
"""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
TEXTURES = ('000','001','002','003','004','005','011','012','013','014','015','021','022','023','024','025','031','032','033','034','035')
SPEEDS = (20,40,60,80,100)
PSEUDO_FORCES = (0.,.5,1.,1.5)
TYPE_MAP = (0,)+(1,)*5+(2,)*5+(3,)*5+(4,)*5
MODELS = ('snn','tsnn','ann','gru')
DURATIONS = ('full','first_spike')
WINDOWS = (25,50,100,150,200)
OVERLAPS = (0,20,40,60)
CAPACITIES = (100,200,500,1000)
GRU_WIDTHS = {100:35,200:69,500:169,1000:335}
ENCODER = dict(a=.02,b=.2,c=-65.,d=8.,k=30.,tau=1.,target_hz=1000.)
SCHEMA = 2
