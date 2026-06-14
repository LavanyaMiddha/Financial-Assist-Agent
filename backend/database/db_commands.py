

class DBCommands:

    def __init__(self, db_name):
        if db_name == "postgres":
            self.connector = 1
        else:
            raise ValueError("Incorrect Database Option")

    def create_db():
        pass

    def delete_db():
        pass

    def create_table():
        pass

    def insert_value():
        pass
