# def father(name):

class Father:
    def __init__(self, name):
        self.name = name
        print("Father__init__ 실행됨.")
        print(self.name, "아빠")
aaa = Father('창훈')

print("==========================")
class Son(Father):
    def __init__(self, name):
        print("Son__init__실행됨 .")
        super().__init__(name)
        print("Son__init__ 종료.")

bbb = Son("재민")