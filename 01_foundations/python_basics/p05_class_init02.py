# def father(name):

class Father:
    def __init__(self, name):
        self.name = name
        print("Father__init__ 실행됨.")
        print(self.name, "아빠")
    babo = 4
aaa = Father('창훈')

print("==========================")
class Son(Father):
    def __init__(self, name):
        print("Son__init__실행됨 .")
        super().__init__(name)
        print("Son__init__ 종료.")
        print("바보+천재:",super().babo + self.cheonje)
        print("바보+천재:",self.babo + self.cheonje)

    cheonje = 5

bbb = Son("재민")

print(bbb.cheonje)
print(Son.cheonje)