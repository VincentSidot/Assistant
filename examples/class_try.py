class GenericClass:
    def __init__(self, name):
        self.name = name

    def display(self):
        print(f"Class name is: {self.name} [{self.__class__.__name__}]")


class TryClass(GenericClass):
    def __init__(self, name):
        super().__init__(name)


if __name__ == "__main__":
    obj = TryClass("TestName")
    obj.display()
