# Robotic Waste Sorting Playbook

## General Rules
- Default gripper force: 50 Newtons
- Always approach items from the top unless specified
- After gripping, always lift vertically 10cm before moving horizontally

## Item-Specific Instructions

### plastic_soda_bottles
- Gripper Force: 55 Newtons
- Approach: From the side at a 45-degree angle to avoid tipping.
- Notes: Lightweight, can be thrown off trajectory by fast arm movements.

### plastic_water_bottles
- Gripper Force: 55 Newtons
- Approach: From the side at a 45-degree angle.
- Notes: Similar to soda bottles but often more crumpled.

### glass_beverage_bottles
- Gripper Force: 65 Newtons
- Approach: Slow and vertical. FRAGILE.
- Notes: Raise 15cm vertically first after grip to clear bin edges.

### aluminum_soda_cans
- Gripper Force: 45 Newtons
- Approach: From the top, vertical.
- Notes: Too much force will crush the can. If crushed, use vision to find the strongest edge.

### cardboard_boxes
- Gripper Force: 60 Newtons
- Approach: Center of the largest flat surface.
- Notes: May require wider gripper setting.

### unknown
- Gripper Force: 50 Newtons
- Approach: Default careful approach.
- Notes: Move to quarantine bin for human inspection.