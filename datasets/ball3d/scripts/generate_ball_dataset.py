"""Reproducible 3D bouncing-ball RGB video dataset with finite-duration random forces.
Dependencies: numpy, matplotlib, imageio, imageio-ffmpeg (for mp4).
"""
from pathlib import Path
import csv
import json
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import animation

# ==================== USER CONFIGURATION ====================
ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / 'data' / 'ball3d_dataset_a_resolution_2048'

#OUTPUT_DIR = Path('ball3d_dataset')

NUM_EPISODES = 20
N_FORCES = 0                 # Exactly N intervals per episode
T_DURATION = 10.0            # seconds per episode
FPS = 30                     # RGB frames per second
PHYSICS_HZ = 120             # integration steps per second
SEED = 10
CUBE_SIDE_M = 4.0
BALL_RADIUS_M = 0.15
BALL_MASS_KG = 1.0
GRAVITY_M_S2 = 9.81
LINEAR_DRAG_KG_S = 0.0
RESTITUTION = 0.9
FORCE_MIN_N = 2.0
FORCE_MAX_N = 14.0
FORCE_DURATION_MIN_S = 0.15
FORCE_DURATION_MAX_S = 0.6
INITIAL_SPEED_MAX_M_S = 1.0
FRAME_SIZE_PX = 2048
SAVE_MP4 = True
SAVE_FRAMES_NPY = False        # RGB arrays can be large
SAVE_PREVIEW_GIF = True       # first episode only
PREVIEW_FPS = 15
# ============================================================

STATE_FIELDS = ['episode_id','step','time_s','x_m','y_m','z_m',
                'vx_m_s','vy_m_s','vz_m_s','ax_m_s2','ay_m_s2','az_m_s2',
                'fx_N','fy_N','fz_N','collision_x','collision_y','collision_z']

def validate_config():
    assert NUM_EPISODES >= 1 and N_FORCES >= 0 and T_DURATION > 0
    assert FPS > 0 and PHYSICS_HZ >= FPS
    assert abs(round(T_DURATION*FPS)-T_DURATION*FPS) < 1e-8
    assert PHYSICS_HZ % FPS == 0, 'PHYSICS_HZ must be divisible by FPS'
    assert abs(round(T_DURATION*PHYSICS_HZ)-T_DURATION*PHYSICS_HZ) < 1e-8
    assert CUBE_SIDE_M > 2*BALL_RADIUS_M > 0 and BALL_MASS_KG > 0
    assert 0 <= RESTITUTION <= 1 and LINEAR_DRAG_KG_S >= 0
    assert 0 <= FORCE_MIN_N <= FORCE_MAX_N
    assert 0 < FORCE_DURATION_MIN_S <= FORCE_DURATION_MAX_S <= T_DURATION
    assert FRAME_SIZE_PX >= 64
    if N_FORCES * FORCE_DURATION_MIN_S > T_DURATION:
        raise ValueError('Too many force intervals for this duration.')

def sample_forces(rng):
    """Nonoverlapping intervals; random starts, directions, durations and magnitudes."""
    if N_FORCES == 0:
        return []
    durations = rng.uniform(FORCE_DURATION_MIN_S, FORCE_DURATION_MAX_S, N_FORCES)
    if durations.sum() > T_DURATION:
        # Rejection keeps the configured duration distribution intact.
        for _ in range(10000):
            durations = rng.uniform(FORCE_DURATION_MIN_S, FORCE_DURATION_MAX_S, N_FORCES)
            if durations.sum() <= T_DURATION:
                break
        else:
            raise ValueError('Cannot place force intervals; reduce N or durations.')
    slack = T_DURATION - durations.sum()
    gaps = rng.dirichlet(np.ones(N_FORCES+1)) * slack
    starts = np.cumsum(np.r_[gaps[0], durations[:-1]+gaps[1:-1]])
    result=[]
    for i,(start,duration) in enumerate(zip(starts,durations)):
        vec = rng.normal(size=3)
        vec /= np.linalg.norm(vec)
        magnitude = rng.uniform(FORCE_MIN_N, FORCE_MAX_N)
        result.append({'force_id':i,'start_s':float(start),
                       'end_s':float(start+duration),'duration_s':float(duration),
                       'fx_N':float(vec[0]*magnitude),
                       'fy_N':float(vec[1]*magnitude),
                       'fz_N':float(vec[2]*magnitude)})
    return result

def simulate_episode(episode_id, rng):
    dt = 1.0 / PHYSICS_HZ
    nsteps = round(T_DURATION*PHYSICS_HZ)
    low = BALL_RADIUS_M
    high = CUBE_SIDE_M-BALL_RADIUS_M
    p = rng.uniform(low+0.2*(high-low), high-0.2*(high-low), size=3)
    v = rng.uniform(-INITIAL_SPEED_MAX_M_S,INITIAL_SPEED_MAX_M_S,size=3)
    forces = sample_forces(rng)
    states=[]
    g=np.array([0.0,0.0,-GRAVITY_M_S2])
    def snapshot(step,acc,force,collision):
        return [episode_id,step,step*dt,*p,*v,*acc,*force,*collision]
    states.append(snapshot(0,g-LINEAR_DRAG_KG_S*v/BALL_MASS_KG,np.zeros(3),[0,0,0]))
    # Semi-implicit Euler. Boundary reflection handles overshoot with a mirror step.
    for step in range(nsteps):
        t=step*dt
        force=np.zeros(3)
        for event in forces:
            # Force is active at the beginning of this integration step.
            if event['start_s'] <= t < event['end_s']:
                force=np.array([event['fx_N'],event['fy_N'],event['fz_N']])
                break
        acc=g+(force-LINEAR_DRAG_KG_S*v)/BALL_MASS_KG
        v += acc*dt
        p += v*dt
        collision=[0,0,0]
        for axis in range(3):
            if p[axis] < low:
                p[axis]=low+(low-p[axis])
                v[axis]=abs(v[axis])*RESTITUTION
                collision[axis]=1
            elif p[axis] > high:
                p[axis]=high-(p[axis]-high)
                v[axis]=-abs(v[axis])*RESTITUTION
                collision[axis]=1
            p[axis]=np.clip(p[axis],low,high)
        states.append(snapshot(step+1,acc,force,collision))
    return np.array(states,dtype=float),forces

def render_frame(state):
    """Fixed oblique camera, identical world scale, no force vectors shown."""
    p=state[3:6]
    fig=plt.figure(figsize=(FRAME_SIZE_PX/100,FRAME_SIZE_PX/100),dpi=100)
    ax=fig.add_axes([0,0,1,1],projection='3d')
    fig.patch.set_facecolor('#10131c')
    ax.set_facecolor('#10131c')
    side=CUBE_SIDE_M
    corners=np.array([[x,y,z] for x in (0,side) for y in (0,side) for z in (0,side)])
    for i,a in enumerate(corners):
        for b in corners[i+1:]:
            if np.count_nonzero(np.abs(a-b)>1e-9)==1:
                ax.plot(*zip(a,b),color='#9aa7ba',lw=.65,alpha=.7)
    # Sphere as a surface (not a point marker).
    u=np.linspace(0,2*np.pi,14)
    w=np.linspace(0,np.pi,9)
    xx=p[0]+BALL_RADIUS_M*np.outer(np.cos(u),np.sin(w))
    yy=p[1]+BALL_RADIUS_M*np.outer(np.sin(u),np.sin(w))
    zz=p[2]+BALL_RADIUS_M*np.outer(np.ones_like(u),np.cos(w))
    ax.plot_surface(xx,yy,zz,color='#f34b47',shade=True,linewidth=0,antialiased=False)
    ax.set(xlim=(0,side),ylim=(0,side),zlim=(0,side))
    ax.set_box_aspect((1,1,1),zoom=.9)
    ax.view_init(elev=22,azim=-60)
    ax.set_axis_off()
    fig.canvas.draw()
    rgb=np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy()
    plt.close(fig)
    return rgb

def save_video(frames,path,fps):
    import imageio.v2 as imageio
    with imageio.get_writer(str(path),fps=fps,codec='libx264',quality=7,macro_block_size=1) as writer:
        for frame in frames:
            writer.append_data(frame)

def main():
    validate_config()
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    config={k:str(v) if isinstance(v,Path) else v for k,v in globals().copy().items()
            if k in ('NUM_EPISODES','N_FORCES','T_DURATION','FPS','PHYSICS_HZ','SEED',
                     'CUBE_SIDE_M','BALL_RADIUS_M','BALL_MASS_KG','GRAVITY_M_S2',
                     'LINEAR_DRAG_KG_S','RESTITUTION','FORCE_MIN_N','FORCE_MAX_N',
                     'FORCE_DURATION_MIN_S','FORCE_DURATION_MAX_S','INITIAL_SPEED_MAX_M_S',
                     'FRAME_SIZE_PX','SAVE_MP4','SAVE_FRAMES_NPY','SAVE_PREVIEW_GIF')}
    (OUTPUT_DIR/'config.json').write_text(json.dumps(config,indent=2))
    import imageio.v2 as imageio
    for episode_id in range(NUM_EPISODES):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,episode_id]))
        states,events=simulate_episode(episode_id,rng)
        folder=OUTPUT_DIR/f'episode_{episode_id:05d}'
        folder.mkdir(exist_ok=True)
        np.save(folder/'states.npy',states)
        with (folder/'states.csv').open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(STATE_FIELDS)
            writer.writerows(states)
        (folder/'forces.json').write_text(json.dumps(events,indent=2))
        stride=PHYSICS_HZ//FPS
        frame_states=states[::stride]
        # Includes t=0 and excludes t=T_DURATION, exactly FPS*T_DURATION frames.
        frame_states=frame_states[:round(FPS*T_DURATION)]
        frames=np.stack([render_frame(s) for s in frame_states])
        np.save(folder/'frame_times_s.npy',frame_states[:,2])
        if SAVE_FRAMES_NPY:
            np.save(folder/'frames_rgb.npy',frames)
        if SAVE_MP4:
            save_video(frames,folder/'video.mp4',FPS)
        if SAVE_PREVIEW_GIF and episode_id==0:
            preview=frames[::max(1,FPS//PREVIEW_FPS)]
            imageio.mimsave(str(OUTPUT_DIR/'preview.gif'),preview,fps=FPS/max(1,FPS//PREVIEW_FPS),loop=0)
        print(f'Episode {episode_id+1}/{NUM_EPISODES}: {len(frames)} frames, {len(events)} forces')
    print(f'Dataset saved to: {OUTPUT_DIR.resolve()}')

if __name__=='__main__':
    main()
