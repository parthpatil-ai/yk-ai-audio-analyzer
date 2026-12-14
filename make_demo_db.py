"""Creates a small demo database (shop.db) so you can test phase 2.
Replace with your real database later.

Catalogue = a few electronics + a kirana (grocery) store range.
Every product has a selling unit and a price for ONE unit:
    unit  'kg'    -> price is Rs per 1 kg
          'L'     -> price is Rs per 1 litre
          'dozen' -> price is Rs per 12 pieces
          'pc'    -> price is Rs per piece / pack
Stock quantity is counted in the same unit (e.g. 25 = 25 kg of rice)."""
import sqlite3

conn = sqlite3.connect("shop.db")
conn.executescript("""
DROP TABLE IF EXISTS products;
DROP TABLE IF EXISTS stock;
CREATE TABLE products (
    product_id TEXT PRIMARY KEY,
    name TEXT, brand TEXT, variant TEXT,
    aliases TEXT,           -- other names customers use, e.g. 'S24, galaxy s24'
    unit TEXT,              -- kg | L | dozen | pc
    price REAL,             -- selling price in Rs for ONE unit (1 kg, 1 L, ...)
    category TEXT           -- shelf the product sits on, e.g. 'Dal', 'Masala'
);
CREATE TABLE stock (
    product_id TEXT, store_id TEXT, quantity INTEGER   -- quantity in product's unit
);

INSERT INTO products (product_id, name, brand, variant, aliases, unit, price) VALUES
 -- Electronics
 ('P001','Galaxy S24','Samsung','128GB Black','S24','pc',74999),
 ('P002','Galaxy S24','Samsung','256GB Black','S24','pc',79999),
 ('P003','iPhone 15','Apple','128GB Blue','iphone 15','pc',69900),
 ('P004','Redmi Note 13 Pro','Xiaomi','8GB 256GB','redmi note 13, mi note 13','pc',25999),
 ('P005','Air Fryer 4.2L','Philips','HD9252','air fryer','pc',8999),

 -- Kirana: rice, atta, flours
 ('K001','Basmati Rice','India Gate','Classic','basmati, basmati chawal, chawal, rice','kg',160),
 ('K002','Sona Masoori Rice','Loose','Regular','sona masoori, chawal, rice','kg',60),
 ('K003','Wheat Atta','Aashirvaad','Whole Wheat','atta, aata, gehun ka aata, wheat flour','kg',55),
 ('K004','Besan','Loose','Gram Flour','besan, gram flour, chane ka aata','kg',100),
 ('K005','Maida','Loose','Refined Flour','maida, refined flour','kg',45),
 ('K006','Sooji','Loose','Semolina','sooji, suji, rava, semolina','kg',50),
 ('K007','Poha','Loose','Medium','poha, chivda, flattened rice','kg',60),

 -- Kirana: dals and pulses
 ('K008','Toor Dal','Loose','Unpolished','toor dal, tur dal, arhar dal, arhar, dal','kg',160),
 ('K009','Moong Dal','Loose','Yellow','moong dal, mung dal, moong','kg',130),
 ('K010','Chana Dal','Loose','Regular','chana dal, chane ki dal','kg',95),
 ('K011','Masoor Dal','Loose','Red','masoor dal, lal dal, masoor','kg',110),
 ('K012','Urad Dal','Loose','White','urad dal, udad dal, urad','kg',140),
 ('K013','Kabuli Chana','Loose','Bold','kabuli chana, chole, chhole, safed chana','kg',140),
 ('K014','Rajma','Loose','Red','rajma, kidney beans','kg',150),

 -- Kirana: sugar, salt, jaggery, tea
 ('K015','Sugar','Loose','Regular','sugar, cheeni, chini, shakkar','kg',46),
 ('K016','Salt','Tata','Iodised','salt, namak, tata namak','kg',28),
 ('K017','Jaggery','Loose','Regular','jaggery, gud, gur','kg',70),
 ('K018','Tea','Tata Tea','Premium','chai patti, chai, tea, tata chai','kg',560),

 -- Kirana: spices (masala)
 ('K019','Turmeric Powder','Loose','Regular','haldi, haldi powder, turmeric','kg',280),
 ('K020','Red Chilli Powder','Loose','Regular','lal mirch, mirchi powder, chilli powder','kg',350),
 ('K021','Coriander Powder','Loose','Regular','dhaniya powder, dhania, coriander','kg',220),
 ('K022','Cumin Seeds','Loose','Regular','jeera, zeera, cumin','kg',500),
 ('K023','Mustard Seeds','Loose','Small','rai, sarson ke beej, mustard seeds','kg',120),
 ('K024','Peanuts','Loose','Raw','moongfali, mungfali, groundnut, peanuts','kg',140),

 -- Kirana: oil, ghee, milk (per litre)
 ('K025','Mustard Oil','Fortune','Kachi Ghani','sarson ka tel, sarson tel, mustard oil','L',190),
 ('K026','Sunflower Oil','Fortune','Refined','refined oil, refined, sunflower oil','L',160),
 ('K027','Cow Ghee','Amul','Pure','ghee, desi ghee, amul ghee','L',650),
 ('K028','Toned Milk','Amul','Taaza','doodh, milk, amul doodh, taaza','L',56),

 -- Kirana: vegetables
 ('K029','Onion','Loose','Regular','pyaz, pyaaz, kanda, onion','kg',40),
 ('K030','Potato','Loose','Regular','aloo, alu, potato','kg',30),
 ('K031','Tomato','Loose','Regular','tamatar, tomato','kg',35),

 -- Kirana: other units
 ('K032','Eggs','Loose','White','anda, ande, eggs','dozen',84),
 ('K033','Parle-G Biscuit','Parle','800g Pack','parle g, parle biscuit, biscuit','pc',90);

UPDATE products SET category = CASE
  WHEN product_id IN ('P001','P002','P003','P004') THEN 'Mobiles'
  WHEN product_id = 'P005' THEN 'Appliances'
  WHEN product_id BETWEEN 'K001' AND 'K007' THEN 'Chawal & Aata'
  WHEN product_id BETWEEN 'K008' AND 'K014' THEN 'Dal'
  WHEN product_id BETWEEN 'K015' AND 'K018' THEN 'Cheeni, Namak & Chai'
  WHEN product_id BETWEEN 'K019' AND 'K024' THEN 'Masala'
  WHEN product_id BETWEEN 'K025' AND 'K028' THEN 'Tel, Ghee & Doodh'
  WHEN product_id BETWEEN 'K029' AND 'K031' THEN 'Sabzi'
  ELSE 'Ande & Biscuit'
END;

INSERT INTO stock VALUES
 ('P001','STORE01',5),
 ('P002','STORE01',0),
 ('P003','STORE01',2),
 ('P004','STORE01',0),
 ('P005','STORE01',7),

 ('K001','STORE01',25),
 ('K002','STORE01',40),
 ('K003','STORE01',50),
 ('K004','STORE01',8),
 ('K005','STORE01',0),
 ('K006','STORE01',12),
 ('K007','STORE01',2),
 ('K008','STORE01',30),
 ('K009','STORE01',15),
 ('K010','STORE01',0),
 ('K011','STORE01',10),
 ('K012','STORE01',1),
 ('K013','STORE01',9),
 ('K014','STORE01',0),
 ('K015','STORE01',60),
 ('K016','STORE01',20),
 ('K017','STORE01',6),
 ('K018','STORE01',4),
 ('K019','STORE01',3),
 ('K020','STORE01',0),
 ('K021','STORE01',2),
 ('K022','STORE01',5),
 ('K023','STORE01',4),
 ('K024','STORE01',10),
 ('K025','STORE01',18),
 ('K026','STORE01',0),
 ('K027','STORE01',6),
 ('K028','STORE01',24),
 ('K029','STORE01',45),
 ('K030','STORE01',60),
 ('K031','STORE01',0),
 ('K032','STORE01',10),
 ('K033','STORE01',15);
""")
conn.commit()
print("shop.db created")
