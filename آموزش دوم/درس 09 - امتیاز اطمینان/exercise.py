# تمرین: تفسیر احتمال به امتیاز اطمینان
for p in (.51,.68,.93):
 label="Circle" if p>=.5 else "Square"
 confidence=max(p,1-p)
 print("کلاس:",label,"اطمینان:",f"{confidence:.0%}")