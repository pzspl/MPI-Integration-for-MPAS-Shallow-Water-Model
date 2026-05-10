# demo.py
from model import MPASShallowWaterModel
from visualizer import MPASVisualizer

def main():
    model = MPASShallowWaterModel(
        mesh_file="./mesh_2562.nc",
        config={
            'H_bg': 1000.0, 'g': 9.80616, 'omega': 7.292e-5,
            'nu_h': 5.0e4, 'nu_bih': 5.0e10,
            'h_max': 100.0, 'u_max': 80.0
        }
    )
    model.set_gaussian_pulse(amplitude=20.0, width=1.2e6)
    viz = MPASVisualizer(model)

    # ... 保存初始图、运行循环 ...
    dt = 300.0
    n_steps = 4200
    plot_interval = 20
    for i in range(n_steps):
        model.step_rk3_ffsi(dt)
        model.check_nan()
        viz.update_energy_history()
        if (i+1) % plot_interval == 0 or i == n_steps-1:
            viz.plot_dashboard(save_path=f"./output/frame_{model.step_count:04d}.png")
    viz.plot_energy_series(save_path="energy_evolution.png")

if __name__ == "__main__":
    main()