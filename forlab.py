import numpy as np
import matplotlib.pyplot as plt
import time


def f(x, y):
    return x**5 * y**3 * (3 - 6*x - 8*y)

def grad_f(x, y):
    fx = x**4 * y**3 * (15 - 36*x - 40*y)
    fy = x**5 * y**2 * (9 - 18*x - 32*y)
    return np.array([fx, fy])

x_exact = 5 / 18
y_exact = 1 / 8
f_exact = f(x_exact, y_exact)


point = np.array([0.2, 0.1], dtype=float)
alpha0 = 100
q = 0.999

eps_f = 1e-12
eps_xy = 1e-8
max_iter = 10000
points = [point.copy()]
values = [f(point[0], point[1])]
start_time = time.time()

for k in range(max_iter):
    x, y = point
    grad = grad_f(x, y)
    alpha = alpha0 * (q ** k)
    new_point = point + alpha * grad

    old_value = f(point[0], point[1])
    new_value = f(new_point[0], new_point[1])

    points.append(new_point.copy())
    values.append(new_value)

    delta_f = abs(new_value - old_value)
    delta_xy = np.linalg.norm(new_point - point)
    point = new_point

    if delta_f < eps_f or delta_xy < eps_xy:
        break

end_time = time.time()
x_res, y_res = point
f_res = f(x_res, y_res)

print("Критерий остановки:")
print("|Δf| < 1e-12 или ||Δx|| < 1e-8")
print()

print("Количество итераций:", k + 1)
print()

print("Полученная точка:")
print("x =", x_res)
print("y =", y_res)
print()

print("Полученное значение функции:")
print(f_res)
print()

print("Точная точка:")
print("(5/18, 1/8)")
print()

print("Точное значение функции:")
print(f_exact)
print()

print("Ошибка по точке:")
print(np.linalg.norm(point - np.array([x_exact, y_exact])))
print()

print("Ошибка по функции:")
print(abs(f_res - f_exact))
print()

print("Время работы:")
print(end_time - start_time)

x_vals = np.linspace(0.05, 0.45, 200)
y_vals = np.linspace(0.03, 0.25, 200)

X, Y = np.meshgrid(x_vals, y_vals)
Z = f(X, Y)

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

ax.plot_surface(X, Y, Z, alpha=0.7)

points_np = np.array(points)

ax.scatter(points_np[:, 0],
           points_np[:, 1],
           values,
           s=25)


ax.scatter(x_exact, y_exact, f_exact, s=100)

ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("f(x,y)")

ax.set_title("Поверхность функции")

plt.show()

plt.figure(figsize=(8, 6))

contours = plt.contour(X, Y, Z, levels=30)

plt.clabel(contours, inline=True, fontsize=8)

plt.plot(points_np[:, 0], points_np[:, 1], marker='o', markersize=3)

plt.scatter([x_exact], [y_exact], s=100)

plt.xlabel("x")
plt.ylabel("y")

plt.title("Линии уровня")

plt.grid()

plt.show()