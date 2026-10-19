import numpy as np
from environment.race_track import RaceTrack
from environment.gate import Gate
from core.collision_checker import CollisionChecker

def analyze_track(seed):
    track = RaceTrack.generate_random_track(num_gates=5, seed=seed)
    print(f"\n=======================================================")
    print(f"ANALYZING TRACK SEED {seed}")
    print(f"=======================================================")
    
    for i in range(len(track.gates)):
        g = track.gates[i]
        print(f"Gate {i}: pos={g.position.round(2)}, euler_deg={np.degrees(g.euler_angles).round(1)}, normal={g.normal.round(2)}")
    
    print("\nInter-gate transitions:")
    for i in range(len(track.gates) - 1):
        g0 = track.gates[i]
        g1 = track.gates[i+1]
        
        d_vec = g1.position - g0.position
        dist = np.linalg.norm(d_vec)
        d_unit = d_vec / dist
        
        n0 = g0.normal
        n1 = g1.normal
        
        cos_exit = np.dot(n0, d_unit)
        cos_entry = np.dot(n1, d_unit)
        
        # Turn angle between exit normal and entry normal
        dot_normals = np.dot(n0, n1)
        angle_normals = np.degrees(np.arccos(np.clip(dot_normals, -1.0, 1.0)))
        
        # Angle between n0 and chord d_vec
        angle_exit = np.degrees(np.arccos(np.clip(cos_exit, -1.0, 1.0)))
        # Angle between chord d_vec and n1
        angle_entry = np.degrees(np.arccos(np.clip(cos_entry, -1.0, 1.0)))
        
        print(f"  Gate {i} -> Gate {i+1}: dist={dist:.2f}m")
        print(f"    Chord vector: {d_vec.round(2)}")
        print(f"    Exit angle from n{i} to chord: {angle_exit:.1f}° (cos={cos_exit:.2f})")
        print(f"    Entry angle from chord to n{i+1}: {angle_entry:.1f}° (cos={cos_entry:.2f})")
        
        # Physical feasibility check:
        # If exit angle > 90°, the chord goes BEHIND gate i!
        # If entry angle > 90°, the chord enters gate i+1 from the FRONT (wrong side)!
        if cos_exit < 0:
            print(f"    [!] HAIRPIN EXIT: Drone must exit through gate {i} along +normal, then reverse direction ({angle_exit:.1f}° turn) to reach gate {i+1}!")
        if cos_entry < 0:
            print(f"    [!] REVERSE ENTRY: Gate {i+1} normal points back toward gate {i} ({angle_entry:.1f}°), so drone must fly PAST gate {i+1} and turn around to enter forward!")

for s in [1000, 1004, 1006, 1010]:
    analyze_track(s)
