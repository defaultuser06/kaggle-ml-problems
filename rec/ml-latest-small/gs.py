def outer():
    secret = 52
    def inner():
        print(secret+1)
    return inner

x = outer()
del outer

__import__("sys").stdout.write(str(x.__closure__[0].cell_contents))