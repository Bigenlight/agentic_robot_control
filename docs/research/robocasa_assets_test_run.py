import mujoco, numpy as np, imageio
m=mujoco.MjModel.from_xml_path('/home/theo_lab/Downloads/agentic_robot_control/docs/research/robocasa_assets_test_scene.xml'); d=mujoco.MjData(m)
print([m.actuator(i).name for i in range(m.nu)])
home=[0,0,0,-1.57079,0,1.57079,-0.7853]
for i,q in enumerate(home):
    d.qpos[m.joint(f'panda/joint{i+1}').qposadr]=q; d.ctrl[i]=q
d.ctrl[7]=255
for j in ('panda/finger_joint1','panda/finger_joint2'): d.qpos[m.joint(j).qposadr]=0.04
mujoco.mj_forward(m,d)
for _ in range(500): mujoco.mj_step(m,d)
for b in ('apple','banana','mug'):
    print(b,d.body(b).xpos.round(3))
r_=None
print('panda q',[round(float(d.qpos[m.joint(f'panda/joint{i}').qposadr]),3) for i in range(1,8)])
print('hand z',d.body('panda/hand').xpos.round(3), 'ncon',d.ncon)
r=mujoco.Renderer(m,720,960)
opt=mujoco.MjvOption(); opt.geomgroup[:]=[0,1,1,0,0,0]  # hide group0 (object collision) & group3 (panda collision); show visuals (obj=1, panda=2)
for cam in ('front',):
    r.update_scene(d,camera=cam,scene_option=opt); img=r.render()
    imageio.imwrite('/home/theo_lab/Downloads/agentic_robot_control/docs/research/robocasa_assets_test_render.png',img)

r.close()
