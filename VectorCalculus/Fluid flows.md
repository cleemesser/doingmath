# laminar fluid flow in a pipe
 
 
 for steady, laminar, incompressible flow in a straight circular pipe, the exact analytical solution is Hagen–Poiseuille flow, which produces a parabolic velocity profile:
\(u(r)=-\frac{1}{4\mu }\frac{dp}{dz}\left(R^{2}-r^{2}\right)\)
This is a classic, real-world 3D example of a non-gradient vector field (similar to the 2D shear flow \(\langle y, 0 \rangle\) from earlier) because friction at the pipe walls creates shear and non-zero curl (\(\nabla \times \mathbf{u} \neq \mathbf{0}\)) throughout the fluid.

Key Variables

• u(r): Fluid velocity along the pipe at radial distance r from the center
• R: Inner radius of the pipe
• μ: Dynamic viscosity of the fluid
• \(\frac{dp}{dz}\): Constant pressure gradient driving the flow along the pipe's length z (negative when flowing in the +z direction)

Flow Behavior & Profile

• At the pipe wall (r = R): u(R) = 0 due to the "no-slip" condition (fluid sticks to the wall).
• At the centerline (r = 0): Velocity reaches its maximum, \(u_{\max} = -\frac{R^2}{4\mu}\frac{dp}{dz}\).
• Average velocity: Exactly half the maximum centerline velocity (\(u_{\text{avg}} = \frac{1}{2}u_{\max}\)).

Volumetric Flow Rate

Integrating this velocity profile across the circular cross-section yields the Hagen–Poiseuille equation for total volumetric flow rate Q:
\(Q=\frac{\pi R^{4}}{8\mu }\left(-\frac{dp}{dz}\right)\)

When No Exact Analytical Solution Exists

The Navier–Stokes equations simplify to this exact parabolic formula only under strict conditions:
• Laminar flow (low Reynolds number, typically Re < 2300)
• Fully developed flow (far enough downstream from the pipe entrance that the profile no longer changes)
• Newtonian, incompressible fluid (constant viscosity and density)
Once the flow becomes turbulent (Re > 4000), chaotic eddies form, and no closed-form analytical solution exists—engineers rely instead on empirical approximations (such as the power-law velocity profile) or computational fluid dynamics (CFD).
Would you like to:
• See how curl and vorticity behave inside this parabolic pipe flow
• Explore the analytical solution for flow between two flat plates (plane Poiseuille flow)
• Build an interactive pipe flow calculator to test how radius, viscosity, and pressure drop affect velocity





Water does not have a single fixed Reynolds number—it is a dimensionless ratio that depends on the pipe diameter and flow speed, not just the fluid itself.
To calculate it for water, you combine water's fluid properties with your specific setup:
\(\text{Re}=\frac{\rho vD}{\mu }=\frac{vD}{\nu }\)

Typical Properties of Water (at 20 °C / 68 °F)

• Density (ρ): ≈ 998 kg/m³
• Dynamic viscosity (μ): ≈ 1.002 × 10⁻³ Pa⋅s
• Kinematic viscosity (ν = μ/ρ): ≈ 1.004 × 10⁻⁶ m²/s

Quick Rule of Thumb (Room-Temperature Water)

Because ν ≈ 10⁻⁶ m²/s at 20 °C, the formula simplifies neatly in metric units:
\(\text{Re}\approx 1,000,000\times v\times D\)
(where v is average flow velocity in m/s and D is pipe inner diameter in meters)

Real-World Examples for Water


Scenario	Diameter (D)	Velocity (v)	Reynolds Number (Re)	Flow Regime
Thin lab capillary tube	1 mm (0.001 m)	0.5 m/s	≈ 500	Laminar (Re < 2,300)
Kitchen faucet / garden hose	15 mm (0.015 m)	1.5 m/s	≈ 22,500	Turbulent (Re > 4,000)
Household main water pipe	25 mm (0.025 m)	2.0 m/s	≈ 50,000	Turbulent (Re > 4,000)


Why Temperature Matters

Water's viscosity drops significantly as it heats up, which increases the Reynolds number for the exact same flow speed and pipe size:
• At 5 °C (cold tap): ν ≈ 1.52 × 10⁻⁶ m²/s (Re is ~34% lower than at 20 °C)
• At 60 °C (hot water heater): ν ≈ 0.47 × 10⁻⁶ m²/s (Re is more than double that at 20 °C)
If you tell me your pipe diameter, flow rate or speed, and water temperature, I can calculate the exact Reynolds number and tell you whether your flow is laminar or turbulent.
