package accessControl;

import accessControl.roleBasedAccess;

public class user {
    public void showAccess(){
        roleBasedAccess testUser = new roleBasedAccess();
        System.out.println("User Access");
        System.out.println(testUser.publicInfo); // accessible
        System.out.println(testUser.protectedInfo); // will not be accessible not a sub class
        System.out.println(testUser.defaultInfo);  //accessible as same package
        System.out.println(testUser.getPrivateInfo()); // accesible as a Same Package



    }

}
