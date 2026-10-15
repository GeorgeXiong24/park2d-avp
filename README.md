# park2d-avp

> **An Efficient Indoor Parking Space 2D Allocation System with Driverless Vehicle Control based on Deep Learning**

An autonomous valet parking (AVP) simulation that allocates an indoor parking bay to a driverless vehicle and then drives the vehicle into it, using a deep-learning model for both bay allocation and motion control.

## Overview

With the rapid development of autonomous driving technology, L4/L5 driverless vehicles are expected to enter indoor car parks in shopping malls, office buildings, and airports. Autonomous Valet Parking (AVP) is a key application for improving user experience and parking efficiency: the user leaves a vehicle at a drop-off zone, and the vehicle selects a bay and parks itself.

This project models the two-dimensional layout of a single-floor indoor car park as prior knowledge before the vehicle moves. The layout records the boundary walls, parking bays, obstacles, and the entrance/exit. The problem is then decomposed into:

- **Layout pre-setting** — generate and edit the car park floor plan.
- **Vehicle abstraction and modeling** — represent a realistic vehicle as a 2D rectangle with physical properties.
- **Deep-learning allocation and motion control** — choose a bay and drive the vehicle into it.

## Problem

Indoor parking environments differ significantly from open roads:

- GPS signals are weak or denied, so vehicles must rely on vision, LiDAR, ultrasonic sensors, and fixed parking-lot sensors for localization and perception.
- Indoor lots are narrow, densely populated with columns, and complex in lane direction, often containing one-way lanes, intersections, dead ends, and temporary obstacles.
- The nearest vacant bay may be a long trip for a heavy vehicle, or a bay that a large vehicle cannot enter.

Existing work already covers vacant-space detection, global planning (A*, Dijkstra, RRT), and trajectory tracking (PID, MPC, reinforcement learning), but onboard sensing alone remains a weak basis for choosing a bay before the vehicle moves. This project uses the full 2D floor layout as prior knowledge so the allocation and driving decisions are made up front.

## Features

1. **Generate and edit a single-floor car park** — create a rectangular single-floor indoor car park with boundary walls, parking bays (some may be marked occupied), at least one obstacle, and entrance/exit. The user can change the building size, add obstacles, or request a new random layout.

2. **Generate a realistic abstract vehicle** — represent a vehicle as a rectangle carrying length, width, mass, powertrain, power curve, wheel positions, and the maximum steering angle. The powertrain is either an electric motor or a petrol engine (described by its number of cylinders). Wheels are not placed at the four corners, reflecting reality.

3. **Allocate a bay according to the vehicle and the layout** — given a vehicle at the entrance and the current car park, select one free bay, excluding walls, obstacles, and occupied bays. The chosen path considers time and energy consumption.

4. **Drive the vehicle into the allocated bay** — move the vehicle from the entrance to the selected bay while respecting its rectangle, wheel positions, and steering limit. The vehicle must not collide with walls, obstacles, other bays, or static vehicles. The drive ends when the vehicle reaches the target bay at an acceptable heading, or when a collision or failed attempt is recorded.

5. **Report arrival, time, and energy** — for each attempt, record whether the vehicle arrived, the time taken, and an estimate of energy use based on the mass, powertrain, power curve, and the motion performed.

## System Modules

| Module Name | Description |
| --- | --- |
| **Car Park Environment Manager** | Creates, customizes, and manages the rectangular single-floor indoor layout, including boundary walls, parking bays (some occupied), obstacles, entrances/exits, and random layout generation. |
| **Vehicle Model Generator** | Represents and configures vehicle properties on a 2D plan, including dimensions, mass, powertrain type (electric/petrol), power curves, wheel placement, and steering limits. |
| **Bay Allocation Engine** | Selects an optimal, unoccupied parking bay for a given vehicle at the entrance by factoring in obstacles, path choices, travel time, and energy consumption. |
| **Model Training** | Manages the input data used to train the vehicle's motion model, defines criteria for keeping training datasets, and compares training iterations (success rate, collision avoidance, path efficiency, etc.). |
| **Main Program** | The overall simulation workflow: invokes the layout and vehicle generators, manages bay allocation, drives the vehicle, and records arrival, time taken, and estimated energy use. |

## Group

- [Dommy](https://github.com/LinDamaaa)
- [George](https://github.com/GeorgeXiong24)
- [Nicole](https://github.com/Nicole6311)
