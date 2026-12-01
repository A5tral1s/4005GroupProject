import random
import arrivalTimes

seat = ["Filled", "Empty"]
businessProb = [0.75, 0.25]
coachProb = [0.85, 0.15]

baggage = [0,1,2]
bagProbcommute = [0.7,0.25,0.05]
bagProbProv= [0.3,0.5,0.2]

arrivalTimes.generate_commute_times()

provBusiness, ProvCoach = arrivalTimes.generate_provincial_seats()
CoachSize = ProvCoach.size
BusinessSize = provBusiness.size

Coachval,Businessval = arrivalTimes.generate_provincial_times(CoachSize, BusinessSize)

print(f"Coach Seats: {Coachval.round(4)}")
print(f"Business Seats: {Businessval.round(4)}")
