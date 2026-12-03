import random
import arrivalTimes

commuteEvents = 24
provincialEvents = 4

seat = ["Filled", "Empty"]
businessProb = [0.75, 0.25]
coachProb = [0.85, 0.15]

baggage = [0,1,2]
bagProbcommute = [0.7,0.25,0.05]
bagProbProv= [0.3,0.5,0.2]

commuteSeeds = arrivalTimes.generate_seed_values(993, commuteEvents)
provSeeds = arrivalTimes.generate_seed_values(993, provincialEvents)

for i in range(commuteEvents):
    provBusiness, ProvCoach = arrivalTimes.generate_provincial_seats(commuteSeeds[i])
    CoachSize = ProvCoach.size
    BusinessSize = provBusiness.size
    Coachload,Business = arrivalTimes.generate_provincial_times(CoachSize, BusinessSize, commuteSeeds[i])
    print(f"Coach Seats: {Coachload.round(4)}")
    print(f"Business Seats: {Business.round(4)}")
