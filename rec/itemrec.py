import numpy as np
import numpy.linalg as la
userRating = {
    1:np.array([5.0,np.nan,5.0,2.0,3.0]),
    2:np.array([4.0,4.0,5.0,2.0,3.0]),
    3:np.array([1.0,1.0,0.0,5.0,1.0]),
    4:np.array([np.nan,4.0,4.0,3.0,2.0]),
}

def userSimilarity(user1,user2):
    U1=userRating[user1]
    U2=userRating[user2]
    rated=~(np.isnan(U1)|np.isnan(U2))
    U1=U1[rated]-userAverage(user1)
    U2=U2[rated]-userAverage(user2)
    return U1@U2/(la.norm(U1)*la.norm(U2))

def userAverage(user):
    U=userRating[user]
    rated=~np.isnan(U)
    return np.mean(U[rated])

def recommend_score(user,item):
    total_rating=0.0
    total_sim=0.0
    for o_user in userRating:
        if o_user==user:
            continue
        sim=userSimilarity(user,o_user)
        print(f"similarity {user} {o_user}: {sim}")
        o_user_rating=userRating[o_user][item]
        if not np.isnan(o_user_rating):
            total_rating+=sim*(o_user_rating-userAverage(o_user))
            total_sim+=sim
    return userAverage(user)+total_rating/total_sim

print(recommend_score(1,1))
print()