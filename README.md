# Numerical Analysis — Interpolation & Numerical Integration

> Mini-project implementing polynomial interpolation and numerical integration methods applied to real-world engineering problems.

---

## Table of Contents

- [Overview](#overview)
- [Problems](#problems)
- [Methods Implemented](#methods-implemented)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Generated Figures](#generated-figures)
- [Dependencies](#dependencies)

---

## Overview

In many industrial and scientific applications, measurements are taken at discrete instants, but we need to know the continuous behavior of a system to compute integral physical quantities.

This project implements and analyzes numerical interpolation and integration methods to solve two concrete engineering problems:

1. **Cooling of an electronic component** — temperature sensor data
2. **Flow in a canal** — velocity measurement data

---

## Problems

### Problem 1 — Electronic Component Cooling

A temperature sensor records the following measurements:

| t (s) | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T (°C) | 90 | 85 | 72 | 63 | 58 | 52 | 48 | 45 | 43 | 41 | 40 |

**Questions:**
- What is the temperature at t = 2.5s? At t = 7.3s?
- What is the total heat dissipated between t = 0 and t = 10s?

### Problem 2 — Canal Flow

Velocity measurements at different positions:

| x (m) | 0 | 0.5 | 1.2 | 1.8 | 2.5 | 3.1 | 3.7 | 4.2 | 4.8 | 5.3 | 6.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v (m/s) | 0 | 2.1 | 3.8 | 5.2 | 6.4 | 7.0 | 7.3 | 7.2 | 6.8 | 5.9 | 4.5 |

Canal width varies as: `w(x) = 0.5 + 0.1x` (m)

**Question:**
- Compute the total volumetric flow rate D = ∫ v(x)·w(x) dx

---

## Methods Implemented

### Interpolation
| Method | Description |
|---|---|
| **Lagrange** | Builds a polynomial using basis polynomials L_i(x) that equal 1 at x_i and 0 at all other points |
| **Newton** | Uses divided differences to compute coefficients once, then evaluates efficiently using Horner's scheme |
| **Runge Phenomenon** | Analysis of interpolation instability with equidistant nodes vs Chebyshev nodes |

### Numerical Integration *(coming soon)*
| Method | Order |
|---|---|
| Rectangle | 1 |
| Trapezoidal | 2 |
| Simpson | 4 |
| Adaptive Simpson | automatic |

---

## Project Structure
```
